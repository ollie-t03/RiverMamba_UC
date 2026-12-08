import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timedelta
import io
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request

BASE_URL = "https://subwaydata.nyc/data/subwaydatanyc_{date}_csv.tar.xz"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def parse_date(date_str: str) -> datetime:
    """Parse a YYYY-MM-DD string into a datetime object."""
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid date format: '{date_str}'. Expected YYYY-MM-DD.")


def process_and_extract_tar_xz(file_path: str, date_str: str, output_dir: str):
    """
    Extract CSVs from a .tar.xz archive, add a 'day' column to each row,
    and atomically save the extracted data to the output directory.
    """
    if not tarfile.is_tarfile(file_path):
        print(f"Error: {file_path} is not a valid tar archive.", file=sys.stderr, flush=True)
        return

    with tarfile.open(file_path, "r:xz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(".csv"):
                continue

            extracted_file = tar.extractfile(member)
            if extracted_file is None:
                continue

            csv_text = io.TextIOWrapper(extracted_file, encoding="utf-8")
            reader = csv.reader(csv_text)

            try:
                header = next(reader)
            except StopIteration:
                continue

            new_header = header + ["day"]
            base_filename = os.path.basename(member.name)
            out_csv_path = os.path.join(output_dir, f"processed_{base_filename}")
            tmp_csv_path = out_csv_path + ".tmp"

            with open(tmp_csv_path, "w", newline="", encoding="utf-8") as out_file:
                writer = csv.writer(out_file)
                writer.writerow(new_header)
                for row in reader:
                    writer.writerow(row + [date_str])

            os.replace(tmp_csv_path, out_csv_path)


def download_one_day(date_str: str, output_dir: str, keep_archives: bool) -> str:
    """Download and extract a single day's archive. Safe to call concurrently."""
    trips_csv = os.path.join(output_dir, f"processed_subwaydatanyc_{date_str}_trips.csv")
    st_csv = os.path.join(output_dir, f"processed_subwaydatanyc_{date_str}_stop_times.csv")
    if (
        os.path.exists(trips_csv) and os.path.getsize(trips_csv) > 0
        and os.path.exists(st_csv) and os.path.getsize(st_csv) > 0
    ):
        return f"skipped {date_str}"

    url = BASE_URL.format(date=date_str)
    archive_path = os.path.join(output_dir, f"subwaydatanyc_{date_str}_csv.tar.xz")

    downloaded = False
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as response, open(archive_path, "wb") as out_file:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    out_file.write(chunk)
            downloaded = True
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return f"missing {date_str} (HTTP 404)"
            if attempt == 3:
                return f"failed {date_str} (HTTP {e.code}: {e.reason})"
            time.sleep(3 * attempt)
        except Exception as e:
            if os.path.exists(archive_path):
                os.remove(archive_path)
            if attempt == 3:
                return f"failed {date_str} ({e})"
            time.sleep(3 * attempt)

    if not downloaded:
        return f"failed {date_str}"

    try:
        process_and_extract_tar_xz(archive_path, date_str, output_dir)
        return f"ok {date_str}"
    except Exception as e:
        return f"extract-error {date_str} ({e})"
    finally:
        if not keep_archives and os.path.exists(archive_path):
            os.remove(archive_path)


def download_range(start_date: datetime, end_date: datetime, output_dir: str, keep_archives: bool, workers: int):
    """Download and process Subway Data NYC archives in parallel across a date range."""
    if start_date > end_date:
        print("Error: Start date must be before or equal to end date.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    dates = []
    cur = start_date
    while cur <= end_date:
        dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    total = len(dates)
    workers = max(1, workers)
    print(f"Downloading {total} day(s) into {output_dir} with {workers} worker(s)...", flush=True)

    done = 0
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_one_day, d, output_dir, keep_archives): d for d in dates}
        for fut in as_completed(futures):
            done += 1
            status = fut.result()
            print(f"[{done}/{total}] {status}", flush=True)
            if status.startswith(("failed", "missing", "extract-error")):
                failed.append(status)

    if failed:
        print(f"\nCompleted with {len(failed)} issue(s):", file=sys.stderr)
        for msg in sorted(failed):
            print(f"  - {msg}", file=sys.stderr)
    else:
        print(f"\nAll {total} day(s) ready in {output_dir}.")


def main():
    parser = argparse.ArgumentParser(
        description="Download and extract NYC subway data archives within a date range."
    )
    parser.add_argument(
        "--start-date",
        type=parse_date,
        required=True,
        help="Start date in YYYY-MM-DD format (inclusive)"
    )
    parser.add_argument(
        "--end-date",
        type=parse_date,
        required=True,
        help="End date in YYYY-MM-DD format (inclusive)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./downloads",
        help="Directory where extracted CSV files will be saved (default: ./downloads)"
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep the original downloaded .tar.xz archive files after extraction"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel download/extraction workers (default: 4)"
    )

    args = parser.parse_args()
    download_range(args.start_date, args.end_date, args.output_dir, args.keep_archives, args.workers)


if __name__ == "__main__":
    main()
