import sys
import os
import numpy as np
import pandas as pd
import time

import core
import config

def export_full_3d_grid(db_name="voxel_database.db", aircraft_key="Tactical/Micro UAV (Black Hornet)"):
    """
    Builds the FULL 3D grid (including air, underground, threats, and terrain)
    and exports every single voxel to a CSV file.
    """
    print(f"Loading map data from {db_name}...")
    db = core.DatabaseManager(db_name)
    terrain_array = db.load_terrain_array()
    threats = db.load_threats()
    
    if terrain_array is None:
        print("Database is empty!")
        return

    print("Building full 3D airspace grid (this takes ~1 second)...")
    # build_grids returns the full 3D dense arrays used by the A* pathfinder
    binary_grid, inflated_grid, cost_map, grid_shape, offsets = core.build_grids(
        terrain_array, threats, aircraft_key
    )
    
    gx, gy, gz = grid_shape
    total_voxels_in_3d = gx * gy * gz
    print(f"3D Grid Shape: {gx} x {gy} x {gz} = {total_voxels_in_3d:,} total voxels (including air)")
    
    print("Flattening arrays to create a 1:1 final dataset for EVERY voxel...")
    # Create arrays of all coordinates
    Z, Y, X = np.meshgrid(np.arange(gz), np.arange(gy), np.arange(gx), indexing='ij')
    
    # Flatten everything
    x_flat = X.ravel()
    y_flat = Y.ravel()
    z_flat = Z.ravel()
    
    is_terrain_flat = binary_grid[x_flat, y_flat, z_flat]
    is_blocked_flat = inflated_grid[x_flat, y_flat, z_flat]
    cost_flat       = cost_map[x_flat, y_flat, z_flat]
    
    print("Constructing DataFrame...")
    df = pd.DataFrame({
        'vx': x_flat,
        'vy': y_flat,
        'vz': z_flat,
        'is_terrain': is_terrain_flat,
        'is_blocked': is_blocked_flat,
        'astar_cost': cost_flat
    })
    
    out_file = "full_3d_voxel_grid.csv"
    print(f"Saving to {out_file} (this might take a minute for millions of rows)...")
    df.to_csv(out_file, index=False)
    
    print(f"\n✅ Done! File saved as {out_file}")
    print("You can now open this CSV in Excel, Pandas, or any other tool to see the data for EVERY single voxel in the 3D space.")

if __name__ == "__main__":
    export_full_3d_grid()
