import sys
import asyncio

if sys.platform == 'win32':
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

import streamlit as st
import pandas as pd
import numpy as np
import re
import io
import json
import time
from difflib import SequenceMatcher

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

st.set_page_config(page_title="Universal Furniture Data Matrix Engine", page_icon="🛡️", layout="wide")

st.markdown("""
    <style>
    .main-title { font-size: 38px; font-weight: bold; color: #1565C0; text-align: center; margin-bottom: 5px; }
    .sub-title { font-size: 16px; color: #374151; text-align: center; margin-bottom: 30px; font-weight: 500; }
    .stButton>button { width: 100%; background-color: #1565C0; color: white; font-weight: bold; height: 55px; border-radius: 8px; font-size: 16px; border: none; }
    .stButton>button:hover { background-color: #0D47A1; color: white; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🛡️ Universal Auto-Discovery Matrix Pipeline AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Structured Detection + HTML Scraping + Optional AI Fallback</div>', unsafe_allow_html=True)

# =========================================================
# CONFIG
# =========================================================
BATCH_SIZE = 10          # rows per AI fallback call - change here if needed
AI_MODEL = "claude-haiku-4-5-20251001"

MASTER_COLUMNS = [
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

# Fields that AI fallback is allowed to fill if missing
AI_FALLBACK_FIELDS = [
    'title', 'sku', 'brand', 'category', 'sub_category', 'subsub', 'collection',
    'height', 'width', 'depth', 'seat_height', 'seat_width', 'seat_depth',
    'arm_height', 'arm_width', 'weight_lbs', 'material', 'finish', 'product_color',
    'product_description'
]

SYNONYM_RULES = {
    'title': ['title', 'product_name', 'product_title', 'items', 'item_name', 'name', 'heading'],
    'sku': ['sku', 'item_number', 'item_no', 'model_no', 'model', 'part_number', 'itemcode'],
    'brand': ['brand', 'manufacturer', 'mfg', 'vendor', 'supplier'],
    'link': ['original_url', 'url', 'link', 'product_url', 'page_url', 'pdp_url'],
    'product_description': ['description', 'deschtml', 'product_description', 'product_desc', 'details', 'bodyhtml', 'long_description', 'text'],
    'options': ['optionshtml', 'product_options', 'options_field', 'options', 'variants'],
    'category': ['cate', 'category', 'categ', 'root_category', 'product_type', 'type'],
    'sub_category': ['sub', 'sub_category', 'subcategory', 'sub_cat'],
    'subsub': ['sub_sub', 'subsub', 'sub_subcategory', 'subsubcategory'],
    'collection': ['collection', 'series', 'line', 'collection_name'],
    'finish': ['finish', 'stain', 'color_finish'],
    'material': ['material', 'fabric', 'construction', 'text1'],
    'product_warranty': ['warranty', 'product_warranty', 'guarantee'],
    'height': ['unit_height', 'height', 'overall_height'],
    'width': ['unit_width', 'width', 'overall_width'],
    'depth': ['unit_depth', 'depth', 'overall_depth'],
    'seat_height': ['seat_height'],
    'seat_width': ['seat_width'],
    'seat_depth': ['seat_depth'],
    'arm_height': ['arm_height'],
    'arm_width': ['arm_width'],
    'weight_lbs': ['unit_weight_lbs_lbs', 'unit_weight_lbs', 'weight', 'lbs', 'unit_weight', 'weight_lbs'],
    'feature_img_source': ['feature', 'feature_img', 'feature_image', 'primary_image', 'main_image', 'image_1', 'image'],
    'product_img_source': ['productimge', 'product_img', 'product_images', 'gallery_images', 'all_images', 'images'],
}


# =========================================================
# TEXT / HTML CLEANING
# =========================================================
def universal_clean_cell(val):
    if pd.isna(val) or str(val).strip().lower() in ['nan', 'null', '', '-', 'none']:
        return np.nan
    text = str(val)
    text = re.sub(r'<script[^>]*>[\s\S]*?</script>', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'<style[^>]*>[\s\S]*?</style>', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'function\s+\w+\s*\([^)]*\)\s*\{[^}]*\}', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'<br\s*/?>|</p>|</div>|</td>|</th>|<li>|</li>|<ul>|</ul>|<ol>|</ol>|<strong>|</strong>|<em>|</em>|<a[^>]*>|</a>|<sup>.*?</sup>', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&nbsp;|&amp;|&reg;|&trade;|&middot;', ' ', text, flags=re.IGNORECASE)
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    cleaned = re.sub(r'\s+', ' ', text).strip()
    return cleaned if len(cleaned) > 0 else np.nan


# =========================================================
# DIMENSION CLEANING
# =========================================================
def clean_format_dimension(num_str):
    if pd.isna(num_str):
        return np.nan
    try:
        num_clean = re.sub(r'[^\d.]', '', str(num_str))
        if num_clean in ('', '.'):
            return np.nan
        num_val = float(num_clean)
        return f'{int(num_val)}"' if num_val.is_integer() else f'{num_val}"'
    except Exception:
        return np.nan


def extract_dim_from_cell(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.lower() in ('nan', 'null', '', '-', 'none'):
        return np.nan
    match = re.search(r'(\d+\.?\d*)', s)
    if not match:
        return np.nan
    return clean_format_dimension(match.group(1))


# =========================================================
# FLUID DIMENSION SCRAPER (fallback - parses full row dump)
# =========================================================
def fluid_dimension_scrapper(text_dump):
    if pd.isna(text_dump):
        return np.nan, np.nan, np.nan

    s = str(text_dump).lower()
    s = s.replace('\\"', '"').replace('”', '"').replace('“', '"')
    s = re.sub(r'\binches\b', '"', s)
    s = re.sub(r'\bin\.?\b(?!\w)', '"', s)
    s = s.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    s = re.sub(r'\s+', ' ', s)

    h, w, d = np.nan, np.nan, np.nan

    cross_labeled = re.findall(r'(\d+\.?\d*)\s*"?\s*([whd])\b', s)
    if len(cross_labeled) >= 2:
        dim_map = {}
        for num, label in cross_labeled:
            if label not in dim_map:
                dim_map[label] = num
        if 'h' in dim_map: h = clean_format_dimension(dim_map['h'])
        if 'w' in dim_map: w = clean_format_dimension(dim_map['w'])
        if 'd' in dim_map: d = clean_format_dimension(dim_map['d'])
        if pd.notna(h) or pd.notna(w) or pd.notna(d):
            return h, w, d

    cross_match_simple = re.search(r'(\d+\.?\d*)\s*"?\s*[xX×]\s*(\d+\.?\d*)\s*"?\s*[xX×]\s*(\d+\.?\d*)\s*"?', s)
    if cross_match_simple:
        return (clean_format_dimension(cross_match_simple.group(3)),
                clean_format_dimension(cross_match_simple.group(1)),
                clean_format_dimension(cross_match_simple.group(2)))

    h_match = re.search(r'(?:unit height|overall height|height|hgt|h)\s*[:\-]\s*(\d+\.?\d*)', s)
    w_match = re.search(r'(?:unit width|overall width|width|wid|w)\s*[:\-]\s*(\d+\.?\d*)', s)
    d_match = re.search(r'(?:unit depth|overall depth|depth|dep|d)\s*[:\-]\s*(\d+\.?\d*)', s)

    if h_match: h = clean_format_dimension(h_match.group(1))
    if w_match: w = clean_format_dimension(w_match.group(1))
    if d_match: d = clean_format_dimension(d_match.group(1))

    return h, w, d


# =========================================================
# HEADER NORMALIZATION
# =========================================================
def normalize_header(col):
    s = str(col).lower().strip()
    s = re.sub(r'<[^>]+>', ' ', s)
    s = re.sub(r'[^\w\s]', ' ', s)
    s = re.sub(r'\s+', '_', s.strip())
    s = re.sub(r'_+', '_', s).strip('_')
    return s


# =========================================================
# AUTO COLUMN DISCOVERY
# =========================================================
def auto_discover_columns_matrix_intelligent(raw_headers):
    mapping_dictionary = {}
    used_columns = set()
    normalized_headers = {col: normalize_header(col) for col in raw_headers}

    for master_target, synonyms in SYNONYM_RULES.items():
        found_col = None

        for actual_col in raw_headers:
            if actual_col in used_columns:
                continue
            if normalized_headers[actual_col] in synonyms:
                found_col = actual_col
                break

        if not found_col:
            best_score = 0
            best_col = None
            for actual_col in raw_headers:
                if actual_col in used_columns:
                    continue
                norm_col = normalized_headers[actual_col]
                for syn in synonyms:
                    score = SequenceMatcher(None, norm_col, syn).ratio()
                    if syn in norm_col or norm_col in syn:
                        score += 0.25
                    if score > best_score and score >= 0.60:
                        best_score = score
                        best_col = actual_col
            if best_col:
                found_col = best_col

        if found_col:
            mapping_dictionary[master_target] = found_col
            used_columns.add(found_col)
        else:
            mapping_dictionary[master_target] = None

    return mapping_dictionary


# =========================================================
# CATEGORY MAP (from "Categories" sheet)
# =========================================================
def build_category_lookup(categories_df):
    lookup = []
    if categories_df is None or categories_df.empty:
        return lookup

    cols = {c.lower().strip(): c for c in categories_df.columns}
    cat_col = cols.get('categories mapping') or cols.get('category') or list(categories_df.columns)[0]
    type_col = cols.get('types') or (list(categories_df.columns)[1] if len(categories_df.columns) > 1 else None)
    sub_col = cols.get('sub type') or (list(categories_df.columns)[2] if len(categories_df.columns) > 2 else None)

    for _, row in categories_df.iterrows():
        category = str(row.get(cat_col, '')).strip() if pd.notna(row.get(cat_col)) else ''
        sub_category = str(row.get(type_col, '')).strip() if type_col and pd.notna(row.get(type_col)) else ''
        subsub = str(row.get(sub_col, '')).strip() if sub_col and pd.notna(row.get(sub_col)) else ''

        if subsub and subsub.lower() != 'nan':
            lookup.append((subsub.lower(), category, sub_category, subsub))
        if sub_category and sub_category.lower() != 'nan':
            lookup.append((sub_category.lower(), category, sub_category, ''))

    lookup.sort(key=lambda x: len(x[0]), reverse=True)
    seen = set()
    deduped = []
    for term, cat, sub, subsub in lookup:
        if term and term not in seen:
            seen.add(term)
            deduped.append((term, cat, sub, subsub))
    return deduped


def classify_category(text_blob, category_lookup):
    text_blob = (text_blob or '').lower()
    for term, cat, sub, subsub in category_lookup:
        if term and term in text_blob:
            return cat or 'Unclassified Furniture', sub or '', subsub or ''
    return 'Unclassified Furniture', '', ''


# =========================================================
# INLINE SNIFFER
# =========================================================
def inline_sniffer(text_dump, keyword_regex):
    if pd.isna(text_dump):
        return np.nan
    match = re.search(keyword_regex, str(text_dump), re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return np.nan


# =========================================================
# IMAGE URL HELPERS
# =========================================================
IMAGE_EXT_PATTERN = re.compile(r'\.(jpg|jpeg|png|webp|gif|bmp|tiff?|svg)(\?|$)', re.IGNORECASE)


def is_image_url(url):
    if IMAGE_EXT_PATTERN.search(url):
        return True
    if re.search(r'(image|img|photo|media)', url, re.IGNORECASE) and re.search(r'\.(jpg|jpeg|png|webp|gif)', url, re.IGNORECASE):
        return True
    return False


# =========================================================
# AI FALLBACK (Layer 3)
# =========================================================
def ai_fill_missing_fields(client, batch_items):
    """
    batch_items: list of dicts: {"row_index": int, "raw_dump": str, "missing_fields": [field,...]}
    Returns: dict {row_index: {field: value, ...}}
    """
    if not batch_items:
        return {}

    prompt_items = []
    for item in batch_items:
        prompt_items.append({
            "row_index": item["row_index"],
            "missing_fields": item["missing_fields"],
            "raw_data": item["raw_dump"][:4000]  # cap length to control token usage
        })

    system_prompt = (
        "You are a furniture catalog data extraction engine. "
        "For each item, read the raw_data (a dump of scraped product fields) and extract ONLY the "
        "values for the fields listed in missing_fields. "
        "Rules:\n"
        "- Dimensions (height, width, depth, seat_height, seat_width, seat_depth, arm_height, arm_width) "
        "must be returned as numbers with inches, formatted like '38\"' or '38.5\"'.\n"
        "- weight_lbs should be a plain number string like '55'.\n"
        "- category/sub_category/subsub should be short furniture taxonomy terms (e.g. 'Living Room', 'Sofas', 'Sectionals').\n"
        "- If a field truly cannot be determined from raw_data, omit it from your output for that item (do not guess).\n"
        "- Respond with ONLY a JSON array, no markdown, no explanation. "
        "Each element: {\"row_index\": <int>, <field>: <value>, ...} containing only the fields you could determine."
    )

    user_prompt = "Extract missing fields for these items:\n" + json.dumps(prompt_items, ensure_ascii=False)

    try:
        response = client.messages.create(
            model=AI_MODEL,
            max_tokens=4000,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )
        text_out = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        text_out = text_out.strip()
        text_out = re.sub(r'^```json\s*|\s*```$', '', text_out, flags=re.MULTILINE).strip()

        parsed = json.loads(text_out)
        results = {}
        for entry in parsed:
            idx = entry.get("row_index")
            if idx is not None:
                results[idx] = {k: v for k, v in entry.items() if k != "row_index"}
        return results
    except Exception as e:
        st.warning(f"⚠️ AI fallback batch failed: {e}")
        return {}


# =========================================================
# MAIN PIPELINE
# =========================================================
def pipeline_execute_master_engine(df_raw, category_lookup=None, ai_client=None, progress_callback=None):
    category_lookup = category_lookup or []

    raw_headers = df_raw.columns.tolist()
    discovered_map = auto_discover_columns_matrix_intelligent(raw_headers)
    extracted_rows = []
    row_dumps = []  # keep raw dumps aligned with extracted_rows for AI fallback

    total_rows = len(df_raw)

    for idx, row in df_raw.iterrows():
        product = {col: np.nan for col in MASTER_COLUMNS}
        row_raw_dump = " \n ".join([f"{k}: {v}" for k, v in row.items() if pd.notna(v)])

        def get_mapped_val(key):
            actual_header = discovered_map.get(key)
            if actual_header and pd.notna(row[actual_header]):
                return str(row[actual_header]).strip()
            return np.nan

        # --- BASIC FIELDS ---
        product['title'] = universal_clean_cell(get_mapped_val('title'))
        product['sku'] = get_mapped_val('sku')
        product['brand'] = get_mapped_val('brand')
        product['collection'] = get_mapped_val('collection')
        product['link'] = get_mapped_val('link')
        product['product_description'] = universal_clean_cell(get_mapped_val('product_description'))
        product['product_warranty'] = universal_clean_cell(get_mapped_val('product_warranty'))
        product['options'] = universal_clean_cell(get_mapped_val('options'))
        product['material'] = get_mapped_val('material')
        product['finish'] = get_mapped_val('finish')
        product['feature_img'] = get_mapped_val('feature_img_source')
        product['product_img'] = get_mapped_val('product_img_source')

        if pd.isna(product['sku']):
            product['sku'] = inline_sniffer(row_raw_dump, r'SKU:\s*([^\n|]+)')
        if pd.isna(product['brand']):
            product['brand'] = inline_sniffer(row_raw_dump, r'Brand:\s*([^\n|]+)')
        if pd.isna(product['collection']):
            product['collection'] = inline_sniffer(row_raw_dump, r'Collection:\s*([^\n|]+)')
        if pd.isna(product['link']):
            product['link'] = inline_sniffer(row_raw_dump, r'(https?://\S+)')

        if pd.notna(product['title']) and "pulaski furniture" in str(product['title']).lower():
            product['title'] = (str(product['title'])
                                 .replace('Pulaski Furniture Bedroom', '')
                                 .replace('Pulaski Furniture Casual Dining', '')
                                 .strip())

        # --- DIMENSIONS ---
        height_val = extract_dim_from_cell(get_mapped_val('height'))
        width_val = extract_dim_from_cell(get_mapped_val('width'))
        depth_val = extract_dim_from_cell(get_mapped_val('depth'))
        seat_h_val = extract_dim_from_cell(get_mapped_val('seat_height'))
        seat_w_val = extract_dim_from_cell(get_mapped_val('seat_width'))
        seat_d_val = extract_dim_from_cell(get_mapped_val('seat_depth'))
        arm_h_val = extract_dim_from_cell(get_mapped_val('arm_height'))
        arm_w_val = extract_dim_from_cell(get_mapped_val('arm_width'))
        weight_val = extract_dim_from_cell(get_mapped_val('weight_lbs'))

        if pd.isna(height_val) and pd.isna(width_val) and pd.isna(depth_val):
            h_cell, w_cell, d_cell = fluid_dimension_scrapper(row_raw_dump)
            height_val, width_val, depth_val = h_cell, w_cell, d_cell

        product['height'] = height_val
        product['width'] = width_val
        product['depth'] = depth_val
        product['seat_height'] = seat_h_val
        product['seat_width'] = seat_w_val
        product['seat_depth'] = seat_d_val
        product['arm_height'] = arm_h_val
        product['arm_width'] = arm_w_val

        if pd.notna(weight_val):
            product['weight_lbs'] = weight_val
        else:
            w_match = re.search(r'(\d+\.?\d*)\s*lbs?\b', row_raw_dump, re.IGNORECASE)
            if w_match:
                product['weight_lbs'] = w_match.group(1)

        if pd.notna(product['width']) and pd.notna(product['depth']) and pd.notna(product['height']):
            product['overall_dimension'] = f"{product['width']} x {product['depth']} x {product['height']}"

        # --- IMAGES ---
        all_urls = re.findall(r'https?://[^\s|",\t\n]+', row_raw_dump)
        img_urls = [u for u in all_urls if is_image_url(u)]
        landing_urls = [u for u in all_urls if u not in img_urls]

        if img_urls:
            if pd.isna(product['feature_img']):
                product['feature_img'] = img_urls[0]
            if pd.isna(product['product_img']):
                product['product_img'] = "|".join(list(dict.fromkeys(img_urls)))
        if landing_urls and pd.isna(product['link']):
            product['link'] = landing_urls[0]

        # --- CATEGORY ---
        raw_source_cat = get_mapped_val('category')
        raw_sub_cat = get_mapped_val('sub_category')
        raw_subsub = get_mapped_val('subsub')

        title_text = str(product['title']).lower() if pd.notna(product['title']) else ""
        cat_text = str(raw_source_cat).lower() if pd.notna(raw_source_cat) else ""
        sub_text = str(raw_sub_cat).lower() if pd.notna(raw_sub_cat) else ""
        subsub_text = str(raw_subsub).lower() if pd.notna(raw_subsub) else ""

        combined_blob = " ".join([cat_text, sub_text, subsub_text, title_text])

        cat, sub, subsub = classify_category(combined_blob, category_lookup)
        product['category'] = cat
        product['sub_category'] = sub if sub else (raw_sub_cat if pd.notna(raw_sub_cat) else np.nan)
        product['subsub'] = subsub if subsub else (raw_subsub if pd.notna(raw_subsub) else np.nan)

        # --- SLUG ---
        if pd.notna(product['title']) and str(product['title']).strip().lower() != 'nan':
            slug_build = str(product['title']).lower().strip()
            slug_build = re.sub(r'[^a-z0-9\s-]', '', slug_build)
            product['slug'] = re.sub(r'[\s-]+', '-', slug_build).strip('-')
            extracted_rows.append(product)
            row_dumps.append(row_raw_dump)

        if progress_callback and total_rows:
            progress_callback(min((idx + 1) / total_rows, 1.0), stage="extract")

    df_out = pd.DataFrame(extracted_rows, columns=MASTER_COLUMNS)
    df_out = df_out.dropna(subset=['title']).drop_duplicates(subset=['title'], keep='first')

    # =========================================================
    # AI FALLBACK PASS (Layer 3)
    # =========================================================
    if ai_client is not None:
        # Re-align row_dumps with the deduped/dropped df_out using original index positions
        df_out = df_out.reset_index(drop=True)
        kept_dumps = [row_dumps[i] for i in df_out.index if i < len(row_dumps)]

        batch_items = []
        for i, dump in zip(df_out.index, kept_dumps):
            missing = [f for f in AI_FALLBACK_FIELDS if pd.isna(df_out.at[i, f]) or str(df_out.at[i, f]).strip() == '']
            if missing:
                batch_items.append({"row_index": int(i), "raw_dump": dump, "missing_fields": missing})

        if batch_items:
            total_batches = (len(batch_items) + BATCH_SIZE - 1) // BATCH_SIZE
            for b_num in range(total_batches):
                batch = batch_items[b_num * BATCH_SIZE: (b_num + 1) * BATCH_SIZE]
                ai_results = ai_fill_missing_fields(ai_client, batch)
                for row_idx, field_values in ai_results.items():
                    for field, value in field_values.items():
                        if field in df_out.columns and (pd.isna(df_out.at[row_idx, field]) or str(df_out.at[row_idx, field]).strip() == ''):
                            df_out.at[row_idx, field] = value
                if progress_callback:
                    progress_callback(min((b_num + 1) / total_batches, 1.0), stage="ai")
                time.sleep(0.2)  # gentle rate limiting

            # Recompute overall_dimension if AI filled in H/W/D
            for i in df_out.index:
                w, d, h = df_out.at[i, 'width'], df_out.at[i, 'depth'], df_out.at[i, 'height']
                if pd.notna(w) and pd.notna(d) and pd.notna(h) and pd.isna(df_out.at[i, 'overall_dimension']):
                    df_out.at[i, 'overall_dimension'] = f"{w} x {d} x {h}"

    return df_out, discovered_map


# =========================================================
# STREAMLIT UI
# =========================================================
with st.sidebar:
    st.subheader("🤖 AI Fallback (Optional)")
    st.caption("Layer 1+2 (column detection + HTML regex) always run. "
               "If you provide an Anthropic API key, any fields still missing "
               "after that will be sent to Claude for extraction.")
    api_key_input = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...")
    use_ai = st.checkbox("Enable AI fallback for missing fields", value=False)
    st.caption(f"Batch size: {BATCH_SIZE} rows/call · Model: {AI_MODEL}")

uploaded_file = st.file_uploader("📂 Upload Raw Scraped Messy Sheet Matrix Here", type=['xlsx', 'csv'])

categories_df = None
sheet_choice = None

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df_input = pd.read_csv(uploaded_file)
        else:
            xls = pd.ExcelFile(uploaded_file)
            sheet_names = xls.sheet_names

            cat_sheet_name = next((s for s in sheet_names if 'categor' in s.lower()), None)
            if cat_sheet_name:
                categories_df = pd.read_excel(uploaded_file, sheet_name=cat_sheet_name)

            data_sheets = [s for s in sheet_names if s != cat_sheet_name]
            sheet_choice = st.selectbox("📑 Select the sheet containing your RAW DATA to process:", data_sheets)
            df_input = pd.read_excel(uploaded_file, sheet_name=sheet_choice)

        st.success(f"📊 Spreadsheet Matrix Connected! Row records count: {len(df_input)}")
        if categories_df is not None:
            st.info(f"🗂️ Category mapping loaded from 'Categories' sheet ({len(categories_df)} rules).")

        if st.button("🚀 Run Advanced Dynamic Scanner"):
            ai_client = None
            if use_ai:
                if not ANTHROPIC_AVAILABLE:
                    st.error("⚠️ `anthropic` package not installed. Run: pip install anthropic")
                elif not api_key_input.strip():
                    st.warning("⚠️ No API key provided — AI fallback skipped, running rule-based only.")
                else:
                    ai_client = anthropic.Anthropic(api_key=api_key_input.strip())

            progress_bar = st.progress(0.0, text="Starting...")

            def progress_cb(frac, stage):
                if stage == "extract":
                    progress_bar.progress(frac * 0.6, text=f"Extracting rows... {int(frac*100)}%")
                else:
                    progress_bar.progress(0.6 + frac * 0.4, text=f"AI fallback batches... {int(frac*100)}%")

            with st.spinner("Processing..."):
                category_lookup = build_category_lookup(categories_df)
                df_final, final_map_report = pipeline_execute_master_engine(
                    df_input, category_lookup, ai_client=ai_client, progress_callback=progress_cb
                )

                progress_bar.progress(1.0, text="Done!")

                output_buffer = io.BytesIO()
                with pd.ExcelWriter(output_buffer, engine='openpyxl') as writer:
                    df_final.to_excel(writer, index=False, sheet_name='Master Catalog Standardized')
                binary_excel = output_buffer.getvalue()

                st.balloons()
                st.success(f"🎉 Done! {len(df_final)} products processed into the 94-column master template.")

                with st.expander("🔍 Column Mapping Report (raw column -> master field)"):
                    for k, v in final_map_report.items():
                        st.write(f"**{k}** ← `{v}`")

                st.dataframe(df_final)

                st.download_button(
                    label="📥 Download Clean 94-Column Excel File Matrix",
                    data=binary_excel,
                    file_name="perfect_master_catalog.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
    except Exception as e:
        st.error(f"Engine Runtime Execution Interrupted: {str(e)}")
        st.exception(e)