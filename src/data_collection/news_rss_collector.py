#!/usr/bin/env python3
"""
src/scraper/news_rss_collector.py
Free, keyless public news collector via Google News RSS (Indonesia) for building
independent ground-truth confirmation registries (A2_Incident_Registry: confirmed_at,
source_authority, fraud_type, location) across arbitrary historical date ranges.
"""

import os
import re
import argparse
import urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import List, Dict

import requests
import pandas as pd

BASE_DIR = "."
DEFAULT_OUT_DIR = os.path.join(BASE_DIR, "data", "scraped")

DEFAULT_QUERIES = [
    '"penipuan QRIS"',
    '"stiker QRIS palsu"',
    '"QRIS palsu" pedagang OR masjid OR toko',
    '"modus QRIS" polisi OR ditangkap OR korban',
    '"QRIS ditimpa" OR "QRIS kotak amal"',
]


def infer_fraud_type(title: str) -> str:
    t = title.lower()
    if any(w in t for w in ["masjid", "kotak amal", "donasi", "infaq", "sedekah"]):
        return "qris_fake_donation"
    if any(w in t for w in ["stiker", "tempel", "ditimpa", "ganti barcode", "barcode palsu"]):
        return "qris_sticker_tampering"
    if any(w in t for w in ["struk", "edit", "bukti transfer", "bukti pembayaran", "fiktif"]):
        return "qris_fake_receipt_spoofing"
    return "qris_other_fraud"


def fetch_google_news_rss(query: str, start_date: str, end_date: str) -> List[Dict]:
    full_q = f"{query} after:{start_date} before:{end_date}"
    encoded = urllib.parse.quote_plus(full_q)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=id&gl=ID&ceid=ID:id"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; QRISResearchCollector/1.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()

    root = ET.fromstring(resp.content)
    items = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source_name = (source_el.text or "").strip() if source_el is not None else ""

        pub_iso = ""
        if pub_raw:
            try:
                pub_iso = parsedate_to_datetime(pub_raw).astimezone(timezone.utc).isoformat()
            except Exception:
                pub_iso = pub_raw

        # Clean trailing " - MediaName" from title
        clean_title = re.sub(r"\s+-\s+[^-]+$", "", title).strip()
        items.append({
            "query": query,
            "confirmed_at_utc": pub_iso,
            "source_authority": source_name,
            "title": clean_title,
            "fraud_type_hint": infer_fraud_type(clean_title),
            "news_url": link,
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            "verification_status_candidate": "V1_PRESS_CANDIDATE",
        })
    return items


def main():
    parser = argparse.ArgumentParser(description="Keyless Indonesian QRIS Fraud News RSS Collector (A2 Ground Truth)")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES, help="Search queries")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on total returned rows (0 = unlimited)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    all_rows: List[Dict] = []
    seen_titles = set()

    for q in args.queries:
        try:
            rows = fetch_google_news_rss(q, args.start, args.end)
            kept = 0
            for r in rows:
                key = r["title"].lower()
                if key not in seen_titles:
                    seen_titles.add(key)
                    all_rows.append(r)
                    kept += 1
            print(f"  ✔ Query {q}: fetched={len(rows)}, unique_added={kept}")
        except Exception as e:
            print(f"  ! Query {q} failed: {e}")

    df = pd.DataFrame(all_rows)
    if len(df) > 0:
        df.sort_values(by="confirmed_at_utc", ascending=True, inplace=True)
        if args.limit > 0:
            df = df.head(args.limit)
        df.insert(0, "news_incident_id", [f"NEWS_INC_{i+1:04d}" for i in range(len(df))])

    out_csv = os.path.join(args.out_dir, f"A2_News_RSS_{args.start}_to_{args.end}.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nDONE: Saved {len(df)} unique Indonesian QRIS fraud news records -> {out_csv}")


if __name__ == "__main__":
    main()
