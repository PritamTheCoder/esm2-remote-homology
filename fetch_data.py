"""Fetches, filters, and taxonomically samples protein sequences from UniProt."""

import random
import sys
from collections import defaultdict

import pandas as pd
import requests

import config

# Lineage entries (UniProtKB taxonomy names) that mark each sampling bucket.
BACTERIUM_SUPERKINGDOMS = {"Bacteria", "Archaea"}
PLANT_KINGDOM = "Viridiplantae"
FUNGUS_KINGDOM = "Fungi"
MAMMAL_CLASS = "Mammalia"
CHORDATE_PHYLUM = "Chordata"


def build_query(pfam_id: str) -> str:
    """Builds a UniProt query that filters to reviewed, length-bounded hits server-side."""
    return (
        f"(xref:pfam-{pfam_id}) AND (reviewed:true) "
        f"AND (length:[{config.MIN_LENGTH} TO {config.MAX_LENGTH}])"
    )


def fetch_family_hits(pfam_id: str) -> list[dict]:
    """Fetches up to MAX_HITS_PER_QUERY matching UniProt entries for a Pfam family, paging as needed."""
    url, params = config.UNIPROT_SEARCH_URL, {
        "query": build_query(pfam_id),
        "fields": "accession,organism_name,length,sequence,lineage",
        "format": "json",
        "size": config.UNIPROT_PAGE_SIZE,
    }
    hits = []
    while url and len(hits) < config.MAX_HITS_PER_QUERY:
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        hits.extend(response.json().get("results", []))
        url, params = response.links.get("next", {}).get("url"), None
    return hits[: config.MAX_HITS_PER_QUERY]


def taxonomy_bucket(lineage: list[str]) -> str:
    """Maps a UniProt taxonomic lineage to one of the six sampling buckets."""
    lineage_set = set(lineage)
    if lineage_set & BACTERIUM_SUPERKINGDOMS:
        return "bacterium"
    if PLANT_KINGDOM in lineage_set:
        return "plant"
    if FUNGUS_KINGDOM in lineage_set:
        return "fungus"
    if MAMMAL_CLASS in lineage_set:
        return "mammal"
    if CHORDATE_PHYLUM in lineage_set:
        return "other_vertebrate"
    return "invertebrate"


def parse_hit(hit: dict, family_name: str) -> dict | None:
    """Extracts the columns we keep from one raw UniProt entry, or None if incomplete."""
    sequence = hit.get("sequence", {}).get("value")
    accession = hit.get("primaryAccession")
    organism = hit.get("organism", {})
    if not sequence or not accession or not organism.get("scientificName"):
        return None
    return {
        "id": accession,
        "family": family_name,
        "organism": organism["scientificName"],
        "length": len(sequence),
        "sequence": sequence,
        "bucket": taxonomy_bucket(organism.get("lineage", [])),
    }


def stratified_sample(rows: list[dict], target: int, rng: random.Random) -> list[dict]:
    """Caps sequences per organism, then round-robins across taxonomic buckets."""
    by_organism: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_organism[row["organism"]].append(row)

    capped = []
    for organism_rows in by_organism.values():
        rng.shuffle(organism_rows)
        capped.extend(organism_rows[: config.MAX_PER_ORGANISM])

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for row in capped:
        by_bucket[row["bucket"]].append(row)
    for bucket_rows in by_bucket.values():
        rng.shuffle(bucket_rows)

    sample = []
    buckets = list(by_bucket.values())
    while buckets and len(sample) < target:
        for bucket_rows in list(buckets):
            if not bucket_rows:
                buckets.remove(bucket_rows)
                continue
            sample.append(bucket_rows.pop())
            if len(sample) == target:
                break
    return sample


def fetch_all_families() -> pd.DataFrame:
    """Fetches, filters, and taxonomically samples sequences for every configured family."""
    rng = random.Random(config.RANDOM_SEED)
    all_rows = []
    for family in config.FAMILIES:
        hits = fetch_family_hits(family.pfam_id)
        rows = [row for hit in hits if (row := parse_hit(hit, family.name)) is not None]
        sample = stratified_sample(rows, config.TARGET_PER_FAMILY, rng)
        for row in sample:
            row.pop("bucket")
        all_rows.extend(sample)
        print(f"{family.name}: kept {len(sample)} of {len(rows)} eligible hits", file=sys.stderr)
    return pd.DataFrame(all_rows, columns=["id", "family", "organism", "length", "sequence"])


def main() -> None:
    """Writes data/proteins.csv, reusing the cached file instead of re-fetching if present."""
    config.DATA_DIR.mkdir(exist_ok=True)
    if config.PROTEINS_CSV.exists():
        print(f"{config.PROTEINS_CSV} already exists, skipping fetch", file=sys.stderr)
        return
    df = fetch_all_families()
    df.to_csv(config.PROTEINS_CSV, index=False)
    print(f"wrote {len(df)} sequences to {config.PROTEINS_CSV}", file=sys.stderr)


if __name__ == "__main__":
    main()
