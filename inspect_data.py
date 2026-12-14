import pandas as pd
import sys

excel_path = 'Crop_Water_Optimization_Dataset.xlsx'
df_dict = pd.read_excel(excel_path, sheet_name='Data_Dictionary')
with open('dict_summary.txt', 'w', encoding='utf-8') as f:
    for _, row in df_dict.iterrows():
        f.write(f"{row['column_name']} | {row['unit']} | {row['definition']} | Formula: {row['formula_or_notes']}\n")

df_sources = pd.read_excel(excel_path, sheet_name='Sources_and_Methodology')
with open('sources_summary.txt', 'w', encoding='utf-8') as f:
    f.write(df_sources.to_string())

df_quality = pd.read_excel(excel_path, sheet_name='Data_Quality_Report')
with open('quality_summary.txt', 'w', encoding='utf-8') as f:
    f.write(df_quality.to_string())

print('Successfully exported summaries.')
