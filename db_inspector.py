# =============================================================================
# db_inspector.py — Interactive Database Inspector
# =============================================================================
# Run this file in your terminal to easily check what is inside any map (.db).
# Usage: python db_inspector.py
# =============================================================================

import os
import sys
from pathlib import Path

import config
from voxel_array import VoxelArray

def main():
    print("\n" + "=" * 60)
    print(" 🗺️  AVIATION MISSION PLANNER - DATABASE INSPECTOR")
    print("=" * 60)

    # Find all .db files in the data/ directory
    db_files = list(config.DATA_DIR.glob("*.db"))

    if not db_files:
        print("\n❌ No database files found in the data/ directory.")
        print("Please run the app and build a map first.")
        sys.exit(0)

    print("\nFound the following map databases:\n")
    for i, db_path in enumerate(db_files):
        # Quick check of file size
        size_mb = db_path.stat().st_size / (1024 * 1024)
        print(f"  [{i + 1}] {db_path.name:<25} ({size_mb:.1f} MB)")

    print(f"  [0] Exit")

    while True:
        try:
            choice = input("\nWhich map do you want to inspect? (Enter number): ").strip()
            if not choice:
                continue
            
            idx = int(choice)
            if idx == 0:
                print("Exiting...")
                sys.exit(0)
            
            if 1 <= idx <= len(db_files):
                selected_db = db_files[idx - 1].name
                break
            else:
                print("Invalid number. Please try again.")
        except ValueError:
            print("Please enter a valid number.")
        except KeyboardInterrupt:
            print("\nExiting...")
            sys.exit(0)

    print("\n" + "-" * 60)
    print(f"Loading '{selected_db}' ... this might take a moment if it's large.")
    print("-" * 60 + "\n")

    # Use VoxelArray to read and summarize the data
    try:
        va = VoxelArray(selected_db)
        va.summary()
    except Exception as e:
        print(f"\n❌ Error reading database: {e}")

if __name__ == "__main__":
    main()
