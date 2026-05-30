import os
import kagglehub
import pandas as pd

def load_spotify_data():
    # 1. Download the latest version via kagglehub
    print("Downloading/Checking for updates from Kaggle...")
    dataset_path = kagglehub.dataset_download("gonzalopezgil/spotify-charts-daily-updated")
    print(f"Dataset stored locally at: {dataset_path}\n")

    # 2. List all files available in the downloaded directory
    print("Files found in this dataset:")
    all_files = os.listdir(dataset_path)
    for file in all_files:
        print(f" - {file}")
    
    # 3. Load the massive daily songs chart as a test
    target_file = "charts_songs_daily.csv.gz"
    if target_file in all_files:
        full_file_path = os.path.join(dataset_path, target_file)
        print(f"\nLoading {target_file} into Pandas (this might take a moment)...")
        
        # Read the compressed file using pyarrow engine for speed
        df = pd.read_csv(full_file_path, compression='gzip', engine='pyarrow', nrows=100000)
        
        print("\n--- Data successfully loaded! Here is a preview: ---")
        print(df.head())
        print("\nColumns available:", df.columns.tolist())
        return df
    else:
        print(f"\nCould not find {target_file} in the directory.")
        return None

if __name__ == "__main__":
    df_sample = load_spotify_data()
