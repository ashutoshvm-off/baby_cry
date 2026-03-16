#!/usr/bin/env python3
"""
Baby Cry Diagnostic System - Data Ingestion Module
Downloads and prepares: Donate-a-Cry, Baby Chillanto, Baby Cry Sense datasets
"""

import os
import sys
import json
import shutil
import zipfile
import tarfile
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def ensure_packages():
    """Install required packages if missing"""
    packages = ['kagglehub', 'gdown', 'requests', 'tqdm']
    for pkg in packages:
        try:
            __import__(pkg)
        except ImportError:
            import subprocess
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])

ensure_packages()

import kagglehub
import gdown
import requests
from tqdm import tqdm

# Configuration
DATA_DIR = Path(__file__).parent.parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Dataset sources
DATASETS = {
    "donate_a_cry": {
        "source": "github",
        "url": "https://github.com/gveres/donateacry-corpus/archive/refs/heads/master.zip",
        "description": "Donate-a-Cry corpus - crowd-sourced baby cry recordings"
    },
    "baby_chillanto": {
        "source": "kaggle",
        "dataset": "warcoder/infant-cry-audio-corpus",
        "description": "Baby Chillanto - infant cry database for pathological detection"
    },
    "baby_cry_sense": {
        "source": "gdrive",
        "file_id": "1nXfZ63F-HWmAV3v4SdXrAy3Y2e1aHdWQ",  # Example ID - replace with actual
        "description": "Baby Cry Sense - labeled cry classification dataset"
    },
    "esc50": {
        "source": "github", 
        "url": "https://github.com/karolpiczak/ESC-50/archive/master.zip",
        "description": "ESC-50 - Environmental Sound Classification (for background noise)"
    }
}


class DatasetDownloader:
    """Handles downloading and extracting datasets from various sources"""
    
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or RAW_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._setup_credentials()
    
    def _setup_credentials(self):
        """Setup API credentials from environment"""
        # Kaggle credentials
        kaggle_username = os.getenv("KAGGLE_USERNAME")
        kaggle_key = os.getenv("KAGGLE_KEY")
        
        if kaggle_username and kaggle_key:
            kaggle_dir = Path.home() / ".kaggle"
            kaggle_dir.mkdir(exist_ok=True)
            kaggle_json = kaggle_dir / "kaggle.json"
            
            with open(kaggle_json, 'w') as f:
                json.dump({"username": kaggle_username, "key": kaggle_key}, f)
            
            # Set permissions (Unix)
            if os.name != 'nt':
                os.chmod(kaggle_json, 0o600)
            
            print("[OK] Kaggle credentials configured")
        else:
            print("[!] Kaggle credentials not found in .env")
    
    def download_from_kaggle(self, dataset: str, output_dir: Path) -> bool:
        """Download dataset from Kaggle using kagglehub"""
        try:
            print(f"  Downloading from Kaggle: {dataset}")
            path = kagglehub.dataset_download(dataset)
            
            # Move to our data directory
            target = output_dir / dataset.split("/")[-1]
            if Path(path).exists():
                shutil.copytree(path, target, dirs_exist_ok=True)
                print(f"  [OK] Downloaded to: {target}")
                return True
        except Exception as e:
            print(f"  [ERROR] Kaggle download failed: {e}")
            return False
        return False
    
    def download_from_gdrive(self, file_id: str, output_path: Path) -> bool:
        """Download file from Google Drive using gdown"""
        try:
            print(f"  Downloading from Google Drive: {file_id[:20]}...")
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, str(output_path), quiet=False)
            print(f"  [OK] Downloaded to: {output_path}")
            return True
        except Exception as e:
            print(f"  [ERROR] GDrive download failed: {e}")
            return False
    
    def download_from_url(self, url: str, output_path: Path) -> bool:
        """Download file from direct URL with progress bar"""
        try:
            print(f"  Downloading from URL: {url[:60]}...")
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            print(f"  [OK] Downloaded to: {output_path}")
            return True
        except Exception as e:
            print(f"  [ERROR] URL download failed: {e}")
            return False
    
    def extract_archive(self, archive_path: Path, output_dir: Path) -> bool:
        """Extract zip or tar archive"""
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            
            if archive_path.suffix == '.zip':
                with zipfile.ZipFile(archive_path, 'r') as zf:
                    zf.extractall(output_dir)
            elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
                with tarfile.open(archive_path, 'r:*') as tf:
                    tf.extractall(output_dir)
            else:
                print(f"  [!] Unknown archive format: {archive_path.suffix}")
                return False
            
            print(f"  [OK] Extracted to: {output_dir}")
            return True
        except Exception as e:
            print(f"  [ERROR] Extraction failed: {e}")
            return False
    
    def download_all(self) -> dict:
        """Download all configured datasets"""
        print("=" * 70)
        print("BABY CRY DIAGNOSTIC - DATA INGESTION")
        print("=" * 70)
        
        results = {}
        
        for name, config in DATASETS.items():
            print(f"\n[{name.upper()}] {config['description']}")
            print("-" * 50)
            
            dataset_dir = self.data_dir / name
            dataset_dir.mkdir(parents=True, exist_ok=True)
            
            success = False
            
            if config["source"] == "kaggle":
                success = self.download_from_kaggle(config["dataset"], dataset_dir)
            
            elif config["source"] == "gdrive":
                output_file = dataset_dir / f"{name}.zip"
                if self.download_from_gdrive(config["file_id"], output_file):
                    success = self.extract_archive(output_file, dataset_dir)
            
            elif config["source"] == "github":
                output_file = dataset_dir / f"{name}.zip"
                if self.download_from_url(config["url"], output_file):
                    success = self.extract_archive(output_file, dataset_dir)
            
            results[name] = success
            print(f"  Status: {'SUCCESS' if success else 'FAILED'}")
        
        return results


def prepare_dataset_structure():
    """Organize downloaded data into standardized structure"""
    print("\n" + "=" * 70)
    print("PREPARING DATASET STRUCTURE")
    print("=" * 70)
    
    # Create processed directories by cry type
    cry_categories = [
        "hungry",
        "pain", 
        "sleepy",
        "discomfort",
        "belly_pain",
        "burping",
        "cold_hot",
        "scared",
        "lonely",
        "unknown",
        "normal",
        "pathological"  # For medical conditions
    ]
    
    for category in cry_categories:
        category_dir = PROCESSED_DIR / category
        category_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {category_dir}")
    
    # Create metadata file
    metadata = {
        "version": "1.0.0",
        "categories": cry_categories,
        "sources": list(DATASETS.keys()),
        "created_at": str(Path(__file__).stat().st_mtime if Path(__file__).exists() else "N/A")
    }
    
    with open(PROCESSED_DIR / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n[OK] Dataset structure prepared at: {PROCESSED_DIR}")


def main():
    """Main entry point for data ingestion"""
    print("\n" + "=" * 70)
    print("BABY CRY DIAGNOSTIC SYSTEM - DATA INGESTION")
    print("Version 1.0.0")
    print("=" * 70)
    
    # Initialize downloader
    downloader = DatasetDownloader()
    
    # Download all datasets
    results = downloader.download_all()
    
    # Prepare standardized structure
    prepare_dataset_structure()
    
    # Print summary
    print("\n" + "=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)
    
    for name, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {name}")
    
    successful = sum(results.values())
    total = len(results)
    print(f"\nTotal: {successful}/{total} datasets downloaded successfully")
    
    if successful == total:
        print("\n[OK] All datasets ready for training!")
    else:
        print("\n[!] Some datasets failed. Check credentials and try again.")


if __name__ == "__main__":
    main()
