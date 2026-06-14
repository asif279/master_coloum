import streamlit as st
import pandas as pd
import numpy as np
import re
import io

# Page Config Setup
st.set_page_config(page_title="Furniture Catalog AI Engine", page_icon="🪑", layout="wide")

# Styling Layer
st.markdown("""
    <style>
    .main-title { font-size: 38px; font-weight: bold; color: #1E3A8A; text-align: center; margin-bottom: 5px; }
    .sub-title { font-size: 16px; color: #555555; text-align: center; margin-bottom: 30px; }
    .stButton>button { width: 100%; background-color: #1E3A8A; color: white; font-weight: bold; height: 50px; border-radius: 8px; }
    .stButton>button:hover { background-color: #111827; color: white; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🪑 Furniture Data Processor AI Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload any messy raw Octoparse data file and instantly get the cleaned 94-column Master Standard Upload File</div>', unsafe_allow_html=True)

def clean_perfect_text(val):
    if pd.isna(val) or str(val).strip().lower() in ['nan', 'null', '', '-']:
        return np.nan
    return re.sub(r'\s+', ' ', str(val)).strip()

# --- THE MAIN ADVANCED EXTRACTION CORE ENGINE ---
def run_nlp_processor(df_raw):
    master_columns = [
        'brand', 'category', 'sub_category', 'subsub', 'link', 'id', 'title', 'sku', 'rank', 'tag', 
        'slug', 'brand_id', 'category_id', 'subcategory_id', 'subsubcategory_id', 'color_id', 
        'overall_dimension', 'bed_size', 'Country_of_origin', 'carton', 'height', 'width', 'depth', 
        'length', 'diameter', 'shelf_size', 'height_top_door', 'seat_height', 'seat_width', 'seat_depth', 
        'arm_height', 'arm_width', 'weight_lbs', 'overall_weight_set', 'inside_width', 'footboard_height', 
        'footboard_width', 'headboard_width', 'headboard_height', 'mirror_size', 'motion_type', 'style', 
        'table_type', 'finish', 'shape', 'number_of_leaves', 'number_of_shelves', 'number_of_drawers', 
        'comfort', 'support', 'material', 'top_material', 'hardware', 'stain', 'collection', 'made_in_usa', 
        'product_color', 'product_fabric', 'product_construction', 'product_disclaimer', 'product_warranty', 
        'product_availability', 'short_description', 'collection_feature', 'product_description', 
        'specification', 'additional_info', 'product_feature', 'options', 'care', 'number_of_doors', 
        'volume', 'color_family', 'assembly', 'seat_cushion', 'leather', 'pillow', 'clock_movement', 
        'rug_height', 'applications', 'cover', 'meta_title', 'regular_price', 'typical_price', 'meta_keyword', 
        'meta_description', 'sitemap_generated_at', 'feature_img', 'product_img', 'status', 'clearance', 
        'bestseller', 'created_at', 'updated_at'
    ]
    
    extracted_rows = []
    
    for idx, row in df_raw.iterrows():
        product = {col: np.nan for col in master_columns}
        row_cells = [str(val) for val in row.values if pd.notna(val)]
        full_row_text = " || ".join(row_cells)
        
        # URLs router
        urls = re.findall(r'https?://[^\s|"]+', full_row_text)
        image_urls = [u for u in urls if any(ext in u.lower() for ext in ['.jpg', '.jpeg', '.png', '.webp', 'imgix.net'])]
        page_urls = [u for u in urls if u not in image_urls and ('iteminformation' in u.lower() or 'product' in u.lower())]
        
        if page_urls: product['link'] = page_urls[0]
        if image_urls: product['feature_img'] = image_urls[0]

        # 🎯 Advanced Slicing Engine (Description + Features block isolation)
        for cell in row_cells:
            cell_str = str(cell)
            if "Product Description:" in cell_str:
                start_idx = cell_str.find("Product Description:") + len("Product Description:")
                end_idx = cell_str.find("Collection Features:") if "Collection Features:" in cell_str else len(cell_str)
                product['product_description'] = clean_perfect_text(cell_str[start_idx:end_idx])
                
            if "Collection Features:" in cell_str:
                start_idx = cell_str.find("Collection Features:") + len("Collection Features:")
                following_triggers = ["Width:", "Material:", "Brand:", "Category:", "Status:", "||"]
                end_idx = len(cell_str)
                for trigger in following_triggers:
                    if trigger in cell_str[start_idx:]:
                        pos = cell_str.find(trigger, start_idx)
                        if pos < end_idx: end_idx = pos
                product['collection_feature'] = clean_perfect_text(cell_str[start_idx:end_idx])

        # Regex Helpers
        def find_text_value(label, text):
            match = re.search(rf'{label}:\s*([^:|"\n\t\r|]+)', text, re.IGNORECASE)
            return clean_perfect_text(match.group(1)) if match else np.nan
            
        def find_numeric_value(label, text):
            match = re.search(rf'{label}:\s*(\d+\.?\d*)', text, re.IGNORECASE)
            return float(match.group(1)) if match else np.nan

        # Data map
        product['sku'] = find_text_value('SKU', full_row_text)
        product['brand'] = find_text_value('Brand', full_row_text)
        product['category'] = find_text_value('Category', full_row_text)
        product['collection'] = find_text_value('Collection', full_row_text)
        product['status'] = find_text_value('Status', full_row_text)
        product['color_family'] = find_text_value('Color Family', full_row_text)
        
        raw_type = find_text_value('Type', full_row_text)
        if pd.notna(raw_type): product['sub_category'] = raw_type.split(',')[0].strip()
            
        for field, target in [('Material', 'material'), ('Finish', 'finish'), ('Style', 'style')]:
            found_matches = re.findall(rf'{field}:\s*([^:|"\n\t\r|]+)', full_row_text, re.IGNORECASE)
            if found_matches: product[target] = ", ".join(sorted(list(set([m.strip() for m in found_matches]))))

        product['width'] = find_numeric_value('Width', full_row_text)
        product['depth'] = find_numeric_value('Depth', full_row_text)
        product['height'] = find_numeric_value('Height', full_row_text)
        product['weight_lbs'] = find_numeric_value('Weight', full_row_text)
        product['volume'] = find_numeric_value('Volume', full_row_text)
        
        if 'Title' in df_raw.columns and pd.notna(row['Title']):
            product['title'] = clean_perfect_text(row['Title'])
        elif 'Description' in df_raw.columns and pd.notna(row['Description']) and not str(row['Description']).startswith('http'):
            product['title'] = clean_perfect_text(row['Description'])

        if pd.notna(product['title']) and str(product['title']).strip().lower() not in ['nan', 'none']:
            product['slug'] = re.sub(r'[^a-z0-9()+-]', '-', str(product['title']).lower()).strip('-')
            
        extracted_rows.append(product)
        
    df_out = pd.DataFrame(extracted_rows, columns=master_columns)
    for text_col in ['brand', 'category', 'sub_category', 'subsub', 'color_family', 'collection']:
        df_out[text_col] = df_out[text_col].astype(str).str.title().replace(['Nan', 'None', 'Null', ''], np.nan)
    return df_out

# --- UI APP INTERACTION ---
uploaded_file = st.file_uploader("📂 Choose your Raw Octoparse File (Excel or CSV)", type=['xlsx', 'csv'])

if uploaded_file is not None:
    # Read the data dynamically regardless of the filename
    try:
        if uploaded_file.name.endswith('.csv'):
            df_input = pd.read_csv(uploaded_file)
        else:
            df_input = pd.read_excel(uploaded_file)
            
        st.success(f"Successfully loaded '{uploaded_file.name}' with {len(df_input)} rows!")
        
        # Trigger Processing
        if st.button("⚡ Start Advanced Data Mapping Engine"):
            with st.spinner("Analyzing text tokens, structural boundaries and generating 94 master template mapping... Please wait..."):
                # Processing core layer execution
                df_final = run_nlp_processor(df_input)
                
                # Convert final excel output directly into memory buffer bytes
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df_final.to_excel(writer, index=False, sheet_name='Master Standard Standardized')
                processed_data = output.getvalue()
                
                st.balloons()
                st.success("🎉 Matrix Mapping Generation Done Successfully!")
                
                # Preview of Output
                st.markdown("### 📋 Quick Preview of Cleaned 94-Column Master Data")
                st.dataframe(df_final.head(5))
                
                # Download Button Activation
                st.download_button(
                    label="📥 Download Final Master Furniture Upload File",
                    data=processed_data,
                    file_name="final_master_furniture_upload.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")