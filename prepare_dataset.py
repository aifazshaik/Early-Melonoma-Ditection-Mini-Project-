import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split
from tqdm import tqdm

metadata_csv = 'HAM10000_metadata.csv'
img_folder_1 = 'HAM10000_images_part_1'
img_folder_2 = 'HAM10000_images_part_2'

train_folder = 'data/train'
validation_folder = 'data/validation'

df = pd.read_csv(metadata_csv)
df['label'] = df['dx'].apply(lambda x: 'melanoma' if x == 'mel' else 'non-melanoma')

train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

def copy_images(dataframe, dest_folder):
    os.makedirs(dest_folder, exist_ok=True)
    for label in dataframe['label'].unique():
        os.makedirs(os.path.join(dest_folder, label), exist_ok=True)

    for _, row in tqdm(dataframe.iterrows(), total=len(dataframe)):
        img_name = row['image_id'] + '.jpg'
        label = row['label']

        src_path1 = os.path.join(img_folder_1, img_name)
        src_path2 = os.path.join(img_folder_2, img_name)

        if os.path.exists(src_path1):
            shutil.copy(src_path1, os.path.join(dest_folder, label, img_name))
        elif os.path.exists(src_path2):
            shutil.copy(src_path2, os.path.join(dest_folder, label, img_name))
        else:
            print(f"Image {img_name} not found!")

print("Preparing training data...")
copy_images(train_df, train_folder)

print("Preparing validation data...")
copy_images(val_df, validation_folder)

print("Dataset preparation completed!")
