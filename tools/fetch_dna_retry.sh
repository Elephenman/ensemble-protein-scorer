#!/bin/bash
# retry loop to fetch PDB14189 DNA-binding protein sequences (P/N) from E-DBPP
cd "$(dirname "$0")/.." || exit 1
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
for round in $(seq 1 60); do
  done_all=1
  for f in PDB14189_P.txt PDB14189_N.txt; do
    dest="data/dna_$f"
    if [ -s "$dest" ]; then echo "[dna] $f present ($(wc -c < "$dest")B)"; continue; fi
    done_all=0
    code=$(curl -sSL -m 90 -A "$UA" "https://raw.githubusercontent.com/rgdalharbi4/E-DBPP/main/data/raw/$f" -o "$dest" -w "%{http_code}" 2>/dev/null)
    echo "[dna] round $round $f HTTP=$code size=$(wc -c < "$dest" 2>/dev/null)"
    [ "$code" = "200" ] || rm -f "$dest"
  done
  [ "$done_all" = "1" ] && echo "[dna] ALL DONE" && exit 0
  sleep 60
done
echo "[dna] rounds exhausted"; exit 1
