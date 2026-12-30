import os  # DDB: paths from env
import pandas as pd
import numpy as np
import re


"""
The result preprocess script
"""

def process_target_generated(text):
    parts = text.split("Test case: ")
    return "\n\n".join(parts[1:])

def remove_including_focal_method(s):
    # Find the index of the start of "focal method"
    index = s.find("Focal method:")
    # If "focal method" is found, return the substring up to "focal method", else return the original string
    if index != -1:
        return s[:index]
    else:
        return s
    
def add_prefix_if_missing(row):
    if "@Test" not in row:
        return "@Test" + row
    return row

def remove_noise(row):
    if "@Test" in row:
        row = re.sub(r'.*?@Test', '@Test', row, flags=re.DOTALL)
    return row

def main():

    file_name = os.environ["RP_IN"]  # DDB: paths from env
    file2 = os.environ["RP_FILE2"]  # DDB: paths from env
    output_name = os.environ["RP_OUT"]  # DDB: paths from env
    df = pd.read_csv(file_name)
    df2 = pd.read_csv(file2)

    if ('starcoder' in file_name) or ('codellama' in file_name):
        # Apply the function to the 'target_generated' column
        df['processed_target_generated'] = df['target_generated'].fillna('').astype(str).apply(process_target_generated)  # DDB: guard NaN/empty outputs
        df['processed_target_generated'] = df['processed_target_generated'].apply(remove_including_focal_method)
        df['processed_target_generated'] = df['processed_target_generated'].apply(add_prefix_if_missing)
        df['processed_target_generated'] = df['processed_target_generated'].apply(remove_noise)
        merged_df = pd.merge(df, df2, on='target', how='inner')
        merged_df['project_id'] = merged_df['project_id_x']
        merged_df['src_fm'] = merged_df['src_fm_x']
        if 'bug_id' not in merged_df.columns and 'bug_id_x' in merged_df.columns:  # DDB: preserve bug_id column
            merged_df['bug_id'] = merged_df['bug_id_x']
        merged_df = merged_df.drop(columns=['project_id_x', 'project_id_y', 'src_fm_x', 'src_fm_y'])
        projects = merged_df['project_id'].unique()
        merged_df = merged_df.drop_duplicates(subset=['processed_target_generated'], keep='first')
        merged_df.to_csv(output_name, index=False)
        print("finish...")
        
    if ('codebert' in file_name) or ('codet5' in file_name):
        # # Apply the function to the 'target_generated' column (CodeT5 and CodeBERT)
        merged_df = pd.merge(df, df2, on='target', how='inner')
        merged_df['src_fm'] = merged_df['src_fm_x']
        merged_df['processed_target_generated'] = merged_df['generated_target_bert']
        merged_df = merged_df.drop(columns=['src_fm_x', 'src_fm_y', 'generated_target_bert'])
        projects = merged_df['project_id'].unique()
        merged_df = merged_df.drop_duplicates(subset=['processed_target_generated'], keep='first')
        print(merged_df.count())
        merged_df.to_csv(output_name, index=False)
        print("finish...")

                
if __name__ == "__main__":
    main()

