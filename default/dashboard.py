import streamlit as st
import pandas as pd
# FIX 1: Increase Pandas Styler cell limit to avoid rendering errors on large dataframes
pd.set_option("styler.render.max_elements", 1353984) 
import json
from collections import Counter
import altair as alt
from pathlib import Path

# =============================================================================
# --- 1. PAGE CONFIGURATION ---
# =============================================================================
st.set_page_config(page_title="Dashboard TFG", layout="wide")
st.title("♻️ Dashboard de Análisis de Sostenibilidad")

# =============================================================================
# --- ESRS DESCRIPTIONS (NEW DATA BLOCK) ---
# =============================================================================

# Dictionary with detailed subtopic descriptions used in Tab 1
ESRS_DESCRIPTIONS = {
    "E1": "E1 (Cambio Climático) se centra en la **Adaptación** y **Mitigación** del cambio climático, el uso de **Energía** y el reporte de **Emisiones de GEI** (Alcances 1, 2 y 3).",
    "E2": "E2 (Contaminación) cubre los impactos en **Aire**, **Agua**, **Suelo**, **Organismos vivos** y la gestión de **Sustancias preocupantes** y **Microplásticos**.",
    "E3": "E3 (Recursos Hídricos y Marinos) aborda el consumo, extracción y descarga de **Agua** y la gestión específica de los **Recursos marinos**.",
    "E4": "E4 (Biodiversidad y Ecosistemas) trata los drivers de la pérdida de biodiversidad (ej. **Uso de suelo**), el estado de las **Especies** y la dependencia de **Servicios ecosistémicos**.",
    "E5": "E5 (Economía Circular) se refiere a la gestión de **Insumos de recursos**, **Flujos de salida** de productos y servicios, y la gestión general de **Residuos**.",
    "S1": "S1 (Fuerza Laboral Propia) cubre las **Condiciones de trabajo**, la **Igualdad de trato y oportunidades** (ej. diversidad, género, formación) y **Otros derechos** laborales de los propios empleados.",
    "S2": "S2 (Trabajadores en la Cadena de Valor) aplica los mismos criterios que S1 a los **Trabajadores en la cadena de valor** (ej. condiciones, igualdad y derechos).",
    "S3": "S3 (Comunidades Afectadas) se enfoca en los impactos en las comunidades: **Derechos económicos, sociales y culturales**, **Derechos civiles y políticos** y derechos de **Pueblos indígenas**.",
    "S4": "S4 (Consumidores y Usuarios Finales) trata impactos relacionados con la **Seguridad** de productos, la **Inclusión social** y la **Información/privacidad** de los usuarios finales.",
    "G1": "G1 (Conducta Empresarial) incluye la **Cultura corporativa**, políticas de **Conducta empresarial** (ej. denunciantes, relaciones con proveedores) y gestión de **Corrupción y soborno**.",
    "NO_MATCH": "NO_MATCH: Entidad que no superó el umbral de confianza (0.35) con ningún tema ESRS."
}

# =============================================================================
# --- 2. FUNCTION TO LOAD RESULTS (MODIFIED FOR ALIASES) ---
# =============================================================================

@st.cache_data
def parse_single_file_content(file_bytes, file_name_ref, use_filename_as_id=False):
    """
    Procesa un SOLO archivo y limpia la extensión si se usa el nombre del archivo.
    """
    content_str = file_bytes.decode("utf-8").strip()
    
    try:
        json_data = json.loads(content_str)
        items = json_data if isinstance(json_data, list) else [json_data]
    except json.JSONDecodeError:
        items = [json.loads(l) for l in content_str.split('\n') if l.strip()]

    extract_data = []
    map_data = []

    for data in items:
        # SELECTION AND CLEANUP LOGIC:
        if use_filename_as_id:
            # Strip the file extension (.json / .jsonl) and use the bare filename as the report identifier
            report_name = file_name_ref.replace(".jsonl", "").replace(".json", "")
        else:
            report_name = data.get("informe", file_name_ref)
        
        # 1. Extracted entities
        for ent in data.get("entidades_extraidas", []):
            ent_copy = ent.copy()
            ent_copy["informe_original"] = report_name
            extract_data.append(ent_copy)
            
        # 2. Mapped entities and objectives (include all columns to avoid KeyError)
        for ent in data.get("entidades_mapeadas", []) + data.get("objetivos_creados", []):
            ent_copy = ent.copy()
            ent_copy["informe_original"] = report_name
            ent_copy["Tipo"] = ent_copy.get("label", "IND/STK")
            ent_copy["Texto"] = ent_copy.get("text", "")
            ent_copy["ESRS"] = ent_copy.get("esrs_match", "NO_MATCH")
            ent_copy["Sub-tema"] = ent_copy.get("subtopic_match", "N/A")
            ent_copy["Mapped By"] = ent_copy.get("mapped_by", "N/A")
            ent_copy["vobj_text"] = ent_copy.get("vobj_text", "N/A")
            ent_copy["Confianza (%)"] = float(ent_copy.get("esrs_score", 0.0)) * 100
            map_data.append(ent_copy)
            
    return extract_data, map_data

@st.cache_data(show_spinner=False)
def process_all_files(uploaded_files_list, use_filename_as_id=False):
    full_extract, full_map = [], []  # Accumulators for all processed files
    for file_obj in uploaded_files_list:
        if hasattr(file_obj, 'getvalue'): 
            f_bytes, f_name = file_obj.getvalue(), file_obj.name
        else:
            f_name, f_bytes = file_obj
        
        # Forward the naming mode flag to the single-file parser
        ex, mp = parse_single_file_content(f_bytes, f_name, use_filename_as_id)
        full_extract.extend(ex)
        full_map.extend(mp)

    if not full_extract: return None, None, None, None
    df_extract = pd.DataFrame(full_extract).rename(columns={"label": "Tipo", "text": "Texto"})
    df_map = pd.DataFrame(full_map)
    informe_names_original = sorted(df_extract['informe_original'].unique())
    return df_map, df_extract, informe_names_original, []

# =============================================================================
# --- 3. SESSION_STATE MANAGEMENT AND FILE LOADING (CLEAN) ---
# =============================================================================

# Initialise persistent session-state variables on first run
if 'app_data' not in st.session_state:
    st.session_state.app_data = None
if 'processed_files_signature' not in st.session_state:
    st.session_state.processed_files_signature = None
if 'custom_groups' not in st.session_state:
    st.session_state.custom_groups = {}
if 'report_aliases' not in st.session_state:
    st.session_state.report_aliases = {}
if 'filters_initialized' not in st.session_state:
    st.session_state.filters_initialized = False

st.sidebar.header("📁 Carga de Resultados")
uploaded_files = st.sidebar.file_uploader(
    "Sube tus archivos JSON/JSONL de extracción", 
    type=["jsonl", "json"],
    accept_multiple_files=True 
)

st.sidebar.header("⚙️ Configuración de Nombres de Carga")
use_filename = st.sidebar.toggle(
    "Usar nombre del archivo como ID", 
    value=False,
    help="Si está activado, elimina la extensión (.json) y usa el nombre del fichero como identificador."
)

# Processing logic for uploaded files
if uploaded_files:
    # Build a signature that captures file identity and the naming toggle so we can
    # skip re-processing when nothing has changed
    current_files_signature = set((f.name, f.size, use_filename) for f in uploaded_files)

    if current_files_signature != st.session_state.processed_files_signature:
        with st.spinner('Procesando datos y limpiando nombres...'):
            st.session_state.app_data = process_all_files(uploaded_files, use_filename_as_id=use_filename)
            st.session_state.processed_files_signature = current_files_signature
            st.session_state.filters_initialized = False  # Force filter reset whenever the loaded dataset changes
            st.rerun() 
            
    st.sidebar.success(f"✅ {len(uploaded_files)} archivo(s) listos.")

# Guard clause: stop execution early when no data has been loaded yet
if st.session_state.app_data is None:
    st.info("👋 **Bienvenido al Analizador CSRD**. Por favor, sube tus archivos JSON en la barra lateral para comenzar el análisis.")
    st.stop()

# Unpack the four values returned by process_all_files from session state
df_map_FULL, df_extract_FULL, informe_names_FULL, _ = st.session_state.app_data
## =============================================================================
# --- 3.5 ALIAS AND GROUP MANAGER (SIDEBAR) FIXED ---
# =============================================================================

# Ensure the alias dictionary exists (defensive re-check after unpacking)
if 'report_aliases' not in st.session_state:
    st.session_state.report_aliases = {}

st.sidebar.markdown("---")

# --- A. RENAME REPORTS (VISUAL ALIASES) ---
with st.sidebar.expander("✏️ Renombrar Informes (Visual)"):
    st.caption("Cambia el nombre de los archivos por nombres de empresa para las gráficas.")
    # Iterate over the original report names returned by the loading function
    for name in informe_names_FULL:
        current_alias = st.session_state.report_aliases.get(name, name)
        new_alias = st.text_input(f"Editar: {name}", value=current_alias, key=f"edit_{name}")
        st.session_state.report_aliases[name] = new_alias

# Helper: resolve a report's original internal name to its user-defined visual alias
def get_visual_name(original_name):
    return st.session_state.report_aliases.get(original_name, original_name)

# --- B. APPLY VISUAL NAMES TO DATAFRAMES ---
# Overwrite the display 'informe' column with the alias while preserving the original ID in 'informe_original'
df_map_FULL['informe'] = df_map_FULL['informe_original'].apply(get_visual_name)
df_extract_FULL['informe'] = df_extract_FULL['informe_original'].apply(get_visual_name)

# Build the list of display names (aliases) used to populate UI selectors
visual_informe_names = sorted(df_extract_FULL['informe'].unique())

# --- C. GROUP / SECTOR MANAGEMENT WITH RENAMING ---
with st.sidebar.expander("🛠️ Gestión de Grupos / Sectores", expanded=True):
    def callback_crear_grupo():
        nuevo = st.session_state.new_grp_input
        if nuevo and nuevo not in st.session_state.custom_groups:
            st.session_state.custom_groups[nuevo] = []
            st.session_state.new_grp_input = ""

    st.text_input("Nombre del nuevo grupo:", key="new_grp_input", on_change=callback_crear_grupo)
    st.button("➕ Crear Grupo", on_click=callback_crear_grupo)
    
    if st.session_state.custom_groups:
        groups_to_del = []
        groups_to_rename = {}

        # Iterate over a snapshot of the keys so we can safely mutate the dict during the loop
        for g_name in list(st.session_state.custom_groups.keys()):
            st.markdown(f"---")
            
            # 1. Allow the user to rename the sector/group
            new_name = st.text_input(f"Editar nombre sector:", value=g_name, key=f"ren_grp_{g_name}")
            if new_name != g_name:
                groups_to_rename[g_name] = new_name
            
            # 2. Report multiselect — options use visual aliases so they match what the user sees
            sel = st.multiselect(
                f"Informes en {new_name}", 
                options=visual_informe_names,
                default=st.session_state.custom_groups[g_name], 
                key=f"sel_{g_name}"
            )
            st.session_state.custom_groups[g_name] = sel
            
            if st.button(f"🗑️ Borrar {g_name}", key=f"del_{g_name}"):
                groups_to_del.append(g_name)

        # Apply any pending group/sector renames atomically
        if groups_to_rename:
            for old, new in groups_to_rename.items():
                st.session_state.custom_groups[new] = st.session_state.custom_groups.pop(old)
            st.rerun()

        # Delete groups marked for removal
        if groups_to_del:
            for g in groups_to_del:
                del st.session_state.custom_groups[g]
            st.rerun()

# --- D. ASSIGN 'GROUP' LABEL TO DATA ---
def assign_group(row_informe):
    for g_name, files in st.session_state.custom_groups.items():
        if row_informe in files:
            return g_name
    return "Sin Agrupar"

df_map_FULL['Grupo'] = df_map_FULL['informe'].apply(assign_group)
df_extract_FULL['Grupo'] = df_extract_FULL['informe'].apply(assign_group)

# =============================================================================
# --- 4. VIEW SELECTOR AND GLOBAL FILTER (DEFINITIVE SOLUTION) ---
# =============================================================================
st.sidebar.header("Selección de Vista")
# Now use visual_informe_names which contains the aliases
view_options = ["Vista Global (Comparativa)"] + visual_informe_names

# Safely initialise the selected view, falling back to the first option if stale
if 'selected_view' not in st.session_state:
    st.session_state.selected_view = view_options[0]
if st.session_state.selected_view not in view_options:
    st.session_state.selected_view = view_options[0]

st.session_state.selected_view = st.sidebar.selectbox("Seleccionar Vista:", view_options, index=view_options.index(st.session_state.selected_view))

# Persist the radio-button index so Streamlit re-renders the widget in the correct position
if 'viz_mode_index' not in st.session_state:
    st.session_state.viz_mode_index = 0  # 0 = Individual reports, 1 = Custom groups

# Logical flag derived from persisted state (True = group mode, False = individual mode)
view_mode_group = False

if st.session_state.selected_view == "Vista Global (Comparativa)":
    st.header("Mostrando: Vista Global (Comparativa)")
    
    # Only show the toggle if groups have been created
    if st.session_state.custom_groups:
        st.write("---")
        col_t1, col_t2 = st.columns([1, 3])
        with col_t1:
            st.write("##### Agrupar por:")
        with col_t2:
            # Callback: fired every time the radio button changes, updates persisted index
            def update_viz_mode():
                # Update the persistent index based on the user's selection
                if st.session_state.radio_viz_mode_widget == "Grupos Personalizados":
                    st.session_state.viz_mode_index = 1
                else:
                    st.session_state.viz_mode_index = 0

            # Radio widget — index is driven by session state, not Streamlit's default
            st.radio(
                "Modo Visual:", 
                ["Informes Individuales", "Grupos Personalizados"], 
                horizontal=True,
                label_visibility="collapsed",
                index=st.session_state.viz_mode_index,  # Force visual position from persisted memory
                key="radio_viz_mode_widget",              # Unique widget key
                on_change=update_viz_mode                 # Update persisted state on every change
            )
            
            # Derive the logical flag from persisted memory, not from the widget value directly
            view_mode_group = (st.session_state.viz_mode_index == 1)

    else:
        # No groups exist (all deleted): reset to individual mode
        st.session_state.viz_mode_index = 0
        view_mode_group = False

    df_map_display = df_map_FULL
    df_extract_display = df_extract_FULL
    
else:
    # Individual Report case
    st.header(f"Mostrando: Informe Individual ({st.session_state.selected_view})")
    df_map_display = df_map_FULL[df_map_FULL['informe'] == st.session_state.selected_view]
    df_extract_display = df_extract_FULL[df_extract_FULL['informe'] == st.session_state.selected_view]
    # In individual view, force False without touching global state (so it remembers when switching back)
    view_mode_group = False

ent_counts_display = Counter(df_extract_display['Tipo'])

# =============================================================================
# --- 5. INITIALIZE TAB FILTERS (FIXED) ---
# =============================================================================
if not st.session_state.filters_initialized:
    # Guard against empty DataFrames or missing columns before calling .unique()
    all_extract_types = sorted(df_extract_FULL['Tipo'].unique()) if not df_extract_FULL.empty else []
    
    # Helper that returns an empty list instead of raising when a column is absent
    def get_unique_safe(df, col_name):
        if col_name in df.columns:
            return sorted(df[col_name].unique())
        return []

    all_map_types = get_unique_safe(df_map_FULL, 'Tipo')
    all_map_esrs = get_unique_safe(df_map_FULL, 'ESRS')
    all_mapped_by = get_unique_safe(df_map_FULL, 'Mapped By')
    
    st.session_state.selected_chart_types = list(all_extract_types)
    st.session_state.chart_sort_order = "Mayor a Menor"
    st.session_state.selected_map_types = list(all_map_types)
    st.session_state.selected_map_esrs = list(all_map_esrs)
    st.session_state.selected_mapped_by = list(all_mapped_by)
    st.session_state.min_conf = 0
    st.session_state.show_no_match = False
    st.session_state.map_sort_order = "ESRS (A-Z)"
    st.session_state.selected_extract_table_types = list(all_extract_types)
    st.session_state.selected_sent_types = ["VOBJ", "IND", "REG"]
    
    st.session_state.filters_initialized = True
# =============================================================================
# --- 6. EXTRACTION STATISTICS AND DENSITY ANALYSIS (SPACING FIXED) ---
# =============================================================================
st.header("📊 Estadísticas de Extracción")

# --- 6.1. Top Metrics (Absolute Values) ---
total_ents = len(df_extract_display)
col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
col_m1.metric("Entidades detectadas", total_ents)
col_m2.metric("Objetivos (VOBJ)", ent_counts_display.get("VOBJ", 0))
col_m3.metric("Indicadores (IND)", ent_counts_display.get("IND", 0))
col_m4.metric("Regulaciones (REG)", ent_counts_display.get("REG", 0))
col_m5.metric("Organizaciones (ORG)", ent_counts_display.get("ORG", 0))
col_m6.metric("Stakeholders (STK)", ent_counts_display.get("STK", 0))

st.subheader("🎯 Densidad de Información y Esfuerzo de Reporte")

# --- NEW: DYNAMIC EXPLANATORY NOTE ---
if st.session_state.selected_view == "Vista Global (Comparativa)":
    if view_mode_group:
        st.info("""
            **Análisis por Grupos:** Los porcentajes muestran la densidad agregada del sector. 
            Se suman todas las entidades de las empresas del grupo y se calcula el peso sobre el total del grupo.
            *(Ideal para comparar el volumen real entre sectores)*.
        """)
    else:
        st.info("""
            **Análisis Individual:** Los porcentajes muestran la media aritmética de todos los informes. 
            Cada informe cuenta por igual, independientemente de su tamaño.
            *(Ideal para evaluar el comportamiento estándar del modelo de extracción)*.
        """)
else:
    st.info(f"**Análisis de Informe Único:** Mostrando la densidad específica de **{st.session_state.selected_view}**.")
    
if not df_extract_display.empty:
    # Choose the grouping dimension: custom groups or individual reports (with alias)
    main_dim = 'Grupo' if view_mode_group else 'informe'
    
    # --- DENSITY CALCULATION: normalise entity counts into percentages per dimension ---
    df_totals = df_extract_display.groupby(main_dim).size().reset_index(name='Total_Entidades')
    df_counts = df_extract_display.groupby([main_dim, 'Tipo']).size().reset_index(name='Conteo_Tipo')
    
    df_ratio = pd.merge(df_counts, df_totals, on=main_dim)
    df_ratio['Densidad (%)'] = (df_ratio['Conteo_Tipo'] / df_ratio['Total_Entidades']) * 100

    tipos_clave = ['IND', 'VOBJ', 'REG', 'STK']
    
    # --- ROW 1: Four donut charts, one per key entity type ---
    st.write("#### Distribución de Densidad Media (Global)")
    cols_donuts = st.columns(4)
    colores_esquema = {'IND': '#4CAF50', 'VOBJ': '#2196F3', 'REG': '#FF9800', 'STK': '#E91E63'}

    for i, t_clave in enumerate(tipos_clave):
        with cols_donuts[i]:
            df_tipo_especifico = df_ratio[df_ratio['Tipo'] == t_clave]
            media_densidad = df_tipo_especifico['Densidad (%)'].mean() if not df_tipo_especifico.empty else 0
            
            donut_data = pd.DataFrame({
                'Category': [t_clave, 'Otros'],
                'Value': [media_densidad, max(0, 100 - media_densidad)]
            })
            
            # Increased height (150 px) to avoid label clipping at the top
            c_donut = alt.Chart(donut_data).mark_arc(innerRadius=40, outerRadius=60).encode(
                theta=alt.Theta(field="Value", type="quantitative"),
                color=alt.Color(field="Category", type="nominal", 
                                scale=alt.Scale(domain=[t_clave, 'Otros'], range=[colores_esquema[t_clave], '#f0f2f6']),
                                legend=None),
                tooltip=['Category', alt.Tooltip('Value', format='.2f', title='%')]
            ).properties(
                width=140, 
                height=150, # Increased from 120 to 150
                title=alt.TitleParams(text=f"Densidad {t_clave}", dy=-10) # Shift title up slightly
            )
            
            st.altair_chart(c_donut, width="stretch")
            st.write(f"<p style='text-align: center; font-size: 0.9rem;'>Media: <b>{media_densidad:.2f}%</b></p>", unsafe_allow_html=True)

    st.divider()

    # --- ROW 2: Horizontal ranking bar chart for a user-selected entity type ---
    col_rank_1, col_rank_2 = st.columns([1, 2])
    
    with col_rank_1:
        st.write("#### 🏆 Ranking de Densidad")
        tipo_a_comparar = st.selectbox("Selecciona tipo para el ranking:", tipos_clave, key="rank_selector_vfinal")
        orden_rank = st.radio("Orden:", ["Descendente", "Ascendente"], horizontal=True, key="order_vfinal")
        
        df_rank = df_ratio[df_ratio['Tipo'] == tipo_a_comparar].copy()
        df_rank = df_rank.sort_values('Densidad (%)', ascending=(orden_rank == "Ascendente"))

    with col_rank_2:
        chart_rank = alt.Chart(df_rank).mark_bar().encode(
            x=alt.X('Densidad (%):Q', title=f"% de {tipo_a_comparar} sobre el total"),
            y=alt.Y(f'{main_dim}:N', sort=None, title=None), 
            color=alt.Color('Densidad (%):Q', scale=alt.Scale(scheme='viridis'), legend=None),
            tooltip=[main_dim, 'Conteo_Tipo', 'Total_Entidades', alt.Tooltip('Densidad (%)', format='.2f')]
        ).properties(height=max(300, len(df_rank) * 25))
        
        st.altair_chart(chart_rank, width="stretch")

    # --- ROW 3: Sortable density heatmap table ---
    st.write("#### 📋 Tabla Comparativa de Densidades (Heatmap)")
    
    df_table = df_ratio[df_ratio['Tipo'].isin(tipos_clave)].pivot(
        index=main_dim, columns='Tipo', values='Densidad (%)'
    ).fillna(0).reset_index()
    
    df_table = pd.merge(df_table, df_totals, on=main_dim)
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        sort_col = st.selectbox("Ordenar tabla por:", [main_dim] + tipos_clave + ['Total_Entidades'], key="sort_vfinal")
    with col_t2:
        sort_dir = st.radio("Sentido:", ["Mayor a Menor", "Menor a Mayor"], horizontal=True, key="dir_vfinal")

    df_table_sorted = df_table.sort_values(sort_col, ascending=(sort_dir == "Menor a Mayor"))
    
    st.dataframe(
        df_table_sorted.style.background_gradient(cmap="YlGnBu", axis=0, subset=tipos_clave).format({
            'IND': '{:.2f}%', 'VOBJ': '{:.2f}%', 'REG': '{:.2f}%', 'STK': '{:.2f}%'
        }), 
        width="stretch"
    )
else:
    st.warning("No hay datos disponibles para el análisis.")

st.divider()

# --- TAB RE-DEFINITION (THIS FIXES THE ERROR) ---
st.header("Resultados del Pipeline")
tab1, tab2, tab3 = st.tabs([
    "📊 Resumen de Mapeo", "📜 Reporte de Mapeo Detallado", 
    "🔬 Desglose de Extracción"
])

# --- TAB 1: Mapping Summary (NO RELEVANT CHANGES IN THIS ITERATION) ---
with tab1:

    
    # Define chart_data at the top of the tab to make it available to all sub-sections
    if not df_map_display.empty:
        chart_data = df_map_display[df_map_display['ESRS'] != 'NO_MATCH']
    else:
        chart_data = pd.DataFrame()
    
    # --- ESRS DEFINITION SECTION ---
    with st.expander("🇪🇺 Referencia Rápida: Estándares ESRS (EFRAG)", expanded=False):
        st.markdown(
            """
            Las **Normas Europeas de Información de Sostenibilidad (NEIS/ESRS)**, desarrollados por EFRAG, proporcionan el marco para los informes bajo la Directiva CSRD. Los temas se agrupan en Ambientales (E), Sociales (S) y Gobernanza (G).
            
            | Estándar | Tema General | Resumen de Enfoque |
            | :--- | :--- | :--- |
            | **E1** | **Cambio Climático** | Adaptación, mitigación, consumo de energía y reporte detallado de **Emisiones de GEI (Alcances 1, 2 y 3)**. |
            | **E2** | **Contaminación** | Impactos en Aire, Agua, Suelo, Organismos vivos, gestión de sustancias preocupantes y **Microplásticos**. |
            | **E3** | **Recursos Hídricos y Marinos** | Consumo, extracción y descarga de agua, y gestión específica de los **Recursos marinos**. |
            | **E4** | **Biodiversidad y Ecosistemas** | Drivers directos de la pérdida de biodiversidad (ej. cambio de uso de suelo), estado de las especies y dependencias de **Servicios ecosistémicos**. |
            | **E5** | **Economía Circular** | Uso de **Insumos de recursos**, gestión de **Flujos de salida** (productos/servicios) y gestión general de **Residuos**. |
            | **S1** | **Fuerza Laboral Propia** | Condiciones de trabajo, igualdad de trato/oportunidades (**Diversidad, género, formación**) y otros derechos laborales. |
            | **S2** | **Trabajadores en la Cadena de Valor** | Impactos en los trabajadores de la cadena de valor (aguas arriba/abajo), cubriendo las mismas áreas de **S1** (condiciones, igualdad y derechos). |
            | **S3** | **Comunidades Afectadas** | Impactos en comunidades locales: derechos económicos/sociales (**vivienda, alimentación, agua**), derechos civiles/políticos y derechos de **Pueblos indígenas**. |
            | **S4** | **Consumidores y Usuarios Finales** | Impactos relacionados con la **Seguridad** de productos/servicios, **Inclusión social** y temas relacionados con la **Información y privacidad**. |
            | **G1** | **Conducta Empresarial** | Cultura corporativa, políticas de **Conducta empresarial** (ej. denunciantes, bienestar animal, **relaciones con proveedores**) y gestión de **Corrupción y soborno**. |
            
            """
        )
    # --- END ESRS SECTION ---

    st.subheader("Resumen del Mapeo (Temas Principales)")


        # --- NEW: ESG DONUT CHART ---
    if not df_map_display.empty:
        # 1. Prepare data: exclude NO_MATCH entries and derive the ESG pillar letter (E, S, G)
        
        chart_data = df_map_display[df_map_display['ESRS'] != 'NO_MATCH']
        df_esg = chart_data.copy()


        if not df_esg.empty:
            # Extract the pillar letter from values like 'E1', 'S2', or 'ESRS E1'.
            # Regex avoids naively taking str[0] which would fail for the 'ESRS E1' prefix format.
            # Priority: letter+digit pattern (E1, S2, G1) → standalone letter → fallback.
            df_esg['Componente'] = df_esg['ESRS'].str.extract(r'([ESG])\d', expand=False)
            df_esg['Componente'] = df_esg['Componente'].fillna(
                df_esg['ESRS'].str.extract(r'\b([ESG])\b', expand=False)
            )
            df_esg['Componente'] = df_esg['Componente'].fillna(
                df_esg['ESRS'].str.split().str[-1].str[0]
            )
            df_esg = df_esg[df_esg['Componente'].isin(['E', 'S', 'G'])]
            
            if not df_esg.empty:
                esg_counts = df_esg['Componente'].value_counts().reset_index()
                esg_counts.columns = ['Componente', 'Cantidad']
                total_esg = esg_counts['Cantidad'].sum()
                esg_counts['Porcentaje'] = esg_counts['Cantidad'] / total_esg
                nombres_completos = {'E': 'Ambiental (E)', 'S': 'Social (S)', 'G': 'Gobernanza (G)'}
                esg_counts['Nombre'] = esg_counts['Componente'].map(nombres_completos)
                
                base = alt.Chart(esg_counts).encode(theta=alt.Theta("Cantidad", stack=True))
                donut = base.mark_arc(innerRadius=60, outerRadius=100).encode(
                    color=alt.Color("Nombre", 
                                    scale=alt.Scale(domain=['Ambiental (E)', 'Social (S)', 'Gobernanza (G)'],
                                                    range=['#4CAF50', '#FF9800', '#2196F3']),
                                    legend=alt.Legend(title="Componente ESG")),
                    order=alt.Order("Cantidad", sort="descending"),
                    tooltip=["Nombre", "Cantidad", alt.Tooltip("Porcentaje", format=".1%")]
                )
                text = base.mark_text(radius=120).encode(
                    text=alt.Text("Porcentaje", format=".1%"),
                    order=alt.Order("Cantidad", sort="descending"),
                    color=alt.value("black")  
                )
                st.write("##### Distribución por Pilares ESG")
                col_esg_1, col_esg_2 = st.columns([2, 1])
                with col_esg_1: st.altair_chart(donut + text, width="stretch")
                with col_esg_2: 
                    st.info("Desglose rápido entre los pilares **Ambiental**, **Social** y **Gobernanza**.")
                    st.dataframe(esg_counts[['Nombre', 'Cantidad', 'Porcentaje']].style.format({'Porcentaje': '{:.1%}'}), width="stretch")
                st.divider()


       
    # --- END NEW ESG CHART ---
    
    # --- COMPARATIVE CHART: adapted to work with both individual reports and custom groups ---
    if st.session_state.selected_view == "Vista Global (Comparativa)" and not df_map_display.empty:
        st.subheader("Contribución % por ESRS")
        
        if chart_data.empty:
            st.warning("No hay datos mapeados a ESRS (excluyendo NO_MATCH).")
        else:
            # 1. Choose the grouping dimension based on the current visualisation mode
            main_dim = 'Grupo' if view_mode_group else 'informe'
            legend_title = 'Sector/Grupo' if view_mode_group else 'Informe'

            # 2. Aggregate entity counts per dimension and ESRS standard
            total_entities_per_dim = df_map_display.groupby(main_dim).size().reset_index(name='Total_Dim')
            esrs_counts_per_dim = chart_data.groupby([main_dim, 'ESRS']).size().reset_index(name='Count_ESRS')
            
            merged_data = pd.merge(esrs_counts_per_dim, total_entities_per_dim, on=main_dim)
            merged_data['Porcentaje'] = (merged_data['Count_ESRS'] / merged_data['Total_Dim'])

            # 3. Render the stacked/normalised bar chart
            comparative_chart = alt.Chart(merged_data).mark_bar().encode(
                x=alt.X('ESRS', title='Estándar ESRS', sort=None),
                y=alt.Y('Porcentaje', stack='normalize', title='Contribución %', axis=alt.Axis(format='%')),
                color=alt.Color(main_dim, title=legend_title),
                tooltip=[main_dim, 'ESRS', 'Count_ESRS', alt.Tooltip('Porcentaje', format='.2%', title='% Contribución')]
            ).interactive()
            
            st.write(f"Comparativa visualizada por: **{legend_title}**")
            st.altair_chart(comparative_chart, width="stretch")

            # --- GROUP BREAKDOWN: show which companies compose each group ---
            if view_mode_group:
                st.caption(f"🔎 **Desglose interno:** ¿Qué empresas componen cada Grupo mostrado arriba?")
                # Stacked bar chart: X=Group, Color=Company
                comp_chart = alt.Chart(chart_data).mark_bar().encode(
                    x=alt.X('Grupo', title="Grupo/Sector"),
                    y=alt.Y('count()', stack='normalize', title='Proporción Interna'),
                    color=alt.Color('informe', title='Empresa'),
                    tooltip=['Grupo', 'informe', 'count()']
                ).interactive()
                st.altair_chart(comp_chart, width="stretch")
            # --- END OF GROUP BREAKDOWN BLOCK ---

        st.divider()
# --- DETAILED ANALYSIS CHARTS (PIE CHART) ---
        st.subheader("Análisis de Distribución (ESRS Seleccionado)")
        
        available_esrs = sorted(merged_data['ESRS'].unique()) if not chart_data.empty else []
        
        if available_esrs:
            col_sel_1, col_sel_2 = st.columns([1,3])
            with col_sel_1:
                 # Persist the selected ESRS so the pie chart survives a Streamlit rerun
                 if 'selected_esrs_pie' not in st.session_state or st.session_state.selected_esrs_pie not in available_esrs:
                     st.session_state.selected_esrs_pie = available_esrs[0]
                 
                 selected_esrs_pie = st.selectbox("Seleccionar ESRS:", available_esrs, key="selected_esrs_pie")
            
            # Filter down to the ESRS selected by the user
            df_pie_data = merged_data[merged_data['ESRS'] == selected_esrs_pie].copy()
            
            # Recalculate relative percentages so slices sum to 100 % within the selected ESRS
            total_contrib = df_pie_data['Porcentaje'].sum()
            df_pie_data['Porcentaje_Pie'] = (df_pie_data['Porcentaje'] / total_contrib) if total_contrib > 0 else 0

            # --- CASE A: Group view — two sub-charts (group weight + internal composition) ---
            if view_mode_group:
                col_grp_1, col_grp_2 = st.columns(2)
                
                with col_grp_1:
                    st.markdown(f"**1. Peso de cada Grupo en {selected_esrs_pie}**")
                    pie_chart_groups = alt.Chart(df_pie_data).mark_arc(outerRadius=100).encode(
                        theta=alt.Theta("Porcentaje_Pie", stack=True),
                        color=alt.Color(main_dim, title="Grupo"),
                        tooltip=[main_dim, alt.Tooltip("Porcentaje_Pie", format=".1%", title="% Total")]
                    )
                    st.altair_chart(pie_chart_groups, width="stretch")
                
                with col_grp_2:
                    st.markdown(f"**2. Composición interna de los Grupos**")
                    # Filter the raw entity data to show per-company breakdown inside each group
                    subset_raw = chart_data[chart_data['ESRS'] == selected_esrs_pie]
                    
                    stacked_composition = alt.Chart(subset_raw).mark_bar().encode(
                        x=alt.X('Grupo', title="Grupo"),
                        y=alt.Y('count()', stack='normalize', title='Proporción Interna'),
                        color=alt.Color('informe', title="Empresa"),
                        tooltip=['Grupo', 'informe', 'count()']
                    ).interactive()
                    st.altair_chart(stacked_composition, width="stretch")

            # --- CASE B: Individual report view — single pie chart ---
            else:
                pie_chart_esrs = alt.Chart(df_pie_data).mark_arc(outerRadius=120).encode(
                    theta=alt.Theta("Porcentaje_Pie", stack=True, title='Contribución %'),
                    color=alt.Color('informe', title="Informe"),
                    tooltip=['informe', alt.Tooltip('Porcentaje_Pie', format='.2f', title='% Contribución')]
                ).properties(title=f"Distribución para {selected_esrs_pie}")
                st.altair_chart(pie_chart_esrs, width="stretch")

        else:
            st.info("No hay datos disponibles para generar gráficos detallados.")

    
    # Main ESRS statistics: absolute counts and percentage breakdown
    if df_map_display.empty:
        st.warning("No se encontraron entidades para procesar.")
    else:
        main_esrs_counts = df_map_display['ESRS'].value_counts()
        main_esrs_perc = df_map_display['ESRS'].value_counts(normalize=True).mul(100)
        df_main_stats = pd.DataFrame({
            'Cantidad': main_esrs_counts, 
            'Porcentaje (%)': main_esrs_perc.round(2)
        }).sort_values('Cantidad', ascending=False)
        st.write("### Estadísticas Globales")
        col_stats_1, col_stats_2 = st.columns(2)
        with col_stats_1: st.dataframe(df_main_stats)
        with col_stats_2: st.bar_chart(df_main_stats['Cantidad'])
    
    # Sub-topic breakdown per ESRS standard
    st.subheader("Desglose de Sub-temas")
    with st.expander("Ver desglose de Sub-temas (para los ESRS que tienen)", expanded=False):
        if df_map_display.empty:
            st.write("No hay datos de mapeo para analizar.")
        else:
            mapped_esrs_ids = df_map_display[df_map_display['ESRS'] != 'NO_MATCH']['ESRS'].unique()
            for esrs_id in sorted(mapped_esrs_ids):
                df_subset = df_map_display[df_map_display['ESRS'] == esrs_id]
                if df_subset[df_subset['Sub-tema'] != 'N/A'].shape[0] > 0:
                    st.write("---")
                    st.write(f"#### {esrs_id}")
                    sub_counts = df_subset['Sub-tema'].value_counts()
                    sub_perc = df_subset['Sub-tema'].value_counts(normalize=True).mul(100)
                    df_sub_stats = pd.DataFrame({'Cantidad': sub_counts, 'Porcentaje (%)': sub_perc.round(2)})
                    st.dataframe(df_sub_stats)
    
# --- SECTION: Mapping quality and confidence score analysis ---
st.subheader("🎯 Análisis de Calidad y Confianza del Mapeo")
if not df_map_display.empty:
    df_map_matched = df_map_display[df_map_display['ESRS'] != 'NO_MATCH']
    
    if df_map_matched.empty:
        st.warning("No se encontraron mapeos exitosos para analizar la confianza.")
    else:
        # Select the dimension column depending on the active visualisation mode
        current_dim = 'Grupo' if (st.session_state.selected_view == "Vista Global (Comparativa)" and view_mode_group) else 'informe'
        
        # Compute mean confidence per dimension and ESRS standard
        df_conf_detail = df_map_matched.groupby([current_dim, 'ESRS'])['Confianza (%)'].mean().reset_index()
        
        # Grouped bar chart with xOffset to place bars side-by-side per ESRS
        chart_conf = alt.Chart(df_conf_detail).mark_bar().encode(
            # X axis: ESRS standard codes
            x=alt.X('ESRS:N', title="Estándar ESRS", axis=alt.Axis(labelAngle=0)),
            # Y axis: mean confidence score (0–100 %)
            y=alt.Y('Confianza (%):Q', title="Confianza Media (%)", scale=alt.Scale(domain=[0, 100])),
            # Colour encodes the comparison dimension (group or individual report)
            color=alt.Color(f'{current_dim}:N', title="Referencia"),
            # xOffset produces the side-by-side (dodged) bar layout
            xOffset=f'{current_dim}:N',
            tooltip=[current_dim, 'ESRS', alt.Tooltip('Confianza (%)', format='.2f')]
        ).properties(height=400)
        
        st.altair_chart(chart_conf, use_container_width=True)
    # Top unmapped entities (NO_MATCH): useful for debugging the knowledge base
    st.subheader("Top Entidades Sin Mapeo (NO_MATCH)")
    st.info("Indicadores (IND) y Stakeholders (STK) que no superaron el umbral de confianza (0.35) con ningún tema ESRS. Muy útil para depurar y mejorar la Base de Conocimiento.")
    if not df_map_display.empty:
        df_no_match = df_map_display[
            (df_map_display['ESRS'] == 'NO_MATCH') & 
            (df_map_display['Tipo'].isin(['IND', 'STK']))
        ]
        if df_no_match.empty:
            st.success("¡Buenas noticias! Todas las entidades IND y STK fueron mapeadas a un tema.")
        else:
            no_match_counts = df_no_match['Texto'].value_counts()
            df_no_match_stats = pd.DataFrame({
                'Entidad No Mapeada': no_match_counts.index,
                'Nº de Veces': no_match_counts.values
            }).head(20)  # Limit to top 20 most frequent unmapped entities
            st.dataframe(df_no_match_stats, width="stretch")

    # Objective mapping method analysis: shows how Phase-5 objectives were classified
    st.subheader("Análisis del Método de Mapeo de Objetivos (OBJ)")
    df_obj_map = df_map_display[df_map_display['Tipo'] == 'OBJ']
    if not df_obj_map.empty:
        st.info("Esta gráfica muestra *cómo* se han clasificado los objetivos (Fase 5), según la lógica jerárquica.")
        map_by_counts = df_obj_map['Mapped By'].value_counts()
        df_map_by_stats = pd.DataFrame({
            'Cantidad': map_by_counts,
            'Porcentaje (%)': df_obj_map['Mapped By'].value_counts(normalize=True).mul(100).round(2)
        }).sort_values('Cantidad', ascending=False)
        col_stats_obj_1, col_stats_obj_2 = st.columns(2)
        with col_stats_obj_1:
            st.dataframe(df_map_by_stats)
        with col_stats_obj_2:
            chart_data_pie = df_map_by_stats.reset_index(names=['Metodo'])
            chart_data_pie['Metodo'] = chart_data_pie['Metodo'].astype('category')
            
            pie_chart = alt.Chart(chart_data_pie).mark_arc(outerRadius=120).encode(
                theta=alt.Theta("Cantidad", stack=True),
                color=alt.Color(field="Metodo", type="nominal", title="Método de Mapeo"),
                order=alt.Order("Cantidad", sort="descending"),
                tooltip=[
                    alt.Tooltip(field="Metodo", type="nominal"), 
                    "Cantidad", 
                    alt.Tooltip("Porcentaje (%)", format=".2f")
                ]
            ).properties(title="Distribución del Método de Mapeo (OBJ)")
            
            st.altair_chart(pie_chart, width="stretch") 
    else:
        st.warning("No se encontraron Objetivos (OBJ) en la vista seleccionada.")


# --- SECTION: Strategic objective analysis — normalised heatmap (% of each entity's strategy) ---
st.divider()
st.subheader("🚀 Análisis de Objetivos Estratégicos por Sub-tema (Normalizado)")

# 1. Filter to OBJ-type entities from the currently displayed DataFrame
df_vobj_map = df_map_display[df_map_display['Tipo'] == 'OBJ']

if not df_vobj_map.empty:
    main_dim = 'Grupo' if (st.session_state.selected_view == "Vista Global (Comparativa)" and view_mode_group) else 'informe'
    
    # 2. Remove rows with missing, empty, or placeholder sub-topic values
    df_vobj_filtered = df_vobj_map[
        (df_vobj_map['Sub-tema'].notna()) & 
        (df_vobj_map['Sub-tema'] != 'N/A') & 
        (df_vobj_map['Sub-tema'] != '')
    ].copy()

    if not df_vobj_filtered.empty:
        # 3. Normalisation: express each sub-topic count as a % of that entity's total objectives
        # Count objectives per dimension (company/group) and sub-topic
        df_vobj_stats = df_vobj_filtered.groupby([main_dim, 'Sub-tema']).size().reset_index(name='Cantidad')
        
        # Total objectives per dimension — used as the denominator for normalisation
        df_total_vobj_per_dim = df_vobj_filtered.groupby(main_dim).size().reset_index(name='Total_Objetivos_Entidad')
        
        # Merge counts with totals and compute the relative percentage
        df_vobj_norm = pd.merge(df_vobj_stats, df_total_vobj_per_dim, on=main_dim)
        df_vobj_norm['Porcentaje_Relativo'] = (df_vobj_norm['Cantidad'] / df_vobj_norm['Total_Objetivos_Entidad']) * 100
        
        # 4. Compute chart dimensions dynamically based on data cardinality
        num_items_y = df_vobj_norm[main_dim].nunique()
        num_items_x = df_vobj_norm['Sub-tema'].nunique()
        dinamic_height = max(400, num_items_y * 50)
        dinamic_width = max(800, num_items_x * 40)
        
        # 5. Build the normalised heatmap
        heatmap_vobj = alt.Chart(df_vobj_norm).mark_rect().encode(
            x=alt.X('Sub-tema:N', 
                    title="Sub-tema ESRS", 
                    axis=alt.Axis(labelAngle=-90, labelLimit=1000, labelPadding=10, tickCount=num_items_x)),
            y=alt.Y(f'{main_dim}:N', title=None, axis=alt.Axis(labelLimit=500)),
            # Colour intensity encodes the relative percentage (not the raw count)
            color=alt.Color('Porcentaje_Relativo:Q', 
                            scale=alt.Scale(scheme='greens'), 
                            title="% de Objetivos sobre el Total"),
            # Tooltip exposes both the relative percentage and the absolute count for context
            tooltip=[
                main_dim, 
                'Sub-tema', 
                alt.Tooltip('Cantidad', title='Nº Objetivos (Absoluto)'),
                alt.Tooltip('Porcentaje_Relativo', format='.2f', title='% de su Estrategia')
            ]
        ).properties(
            width=dinamic_width, 
            height=dinamic_height,
            title="Mapa de Calor Estratégico (Distribución Proporcional de Metas)"
        ).configure_axis(
            labelOverlap=False 
        )
        
        st.info("💡 **Nota de normalización:** El color indica qué peso tiene ese sub-tema dentro de la estrategia de cada empresa. Esto permite comparar enfoques aunque una empresa reporte más objetivos que otra.")
        st.altair_chart(heatmap_vobj, use_container_width=False)
    else:
        st.info("No hay sub-temas específicos asociados a los objetivos detectados.")
else:
    st.info("No se han detectado objetivos (VOBJ) en esta selección.")



# --- TAB 2: Detailed mapping report with filters ---
with tab2:
    st.subheader("Tabla de Resultados de Mapeo (IND, STK, OBJ)")
    
    # --- CONFIDENCE SCORE EXPLANATION ---
    with st.expander("💡 ¿Qué es el indicador de 'Confianza (%)'?", expanded=False):
        st.info("El indicador de Confianza (o Cosine Similarity) mide la similitud semántica...")
        
    with st.container(border=True):
        st.write("#### Filtros del Reporte de Mapeo")
        c1, c2, c3 = st.columns(3)  # Three filter columns
        with c1:
            st.multiselect("Filtrar por Tipo", options=sorted(df_map_FULL.get('Tipo', []).unique()), key="selected_map_types")
            st.multiselect("Filtrar por ESRS", options=sorted(df_map_FULL.get('ESRS', []).unique()), key="selected_map_esrs")
        with c2:
            st.slider("Confianza Mínima (%)", 0, 100, key="min_conf")
            st.checkbox("Mostrar 'NO_MATCH'", key="show_no_match")
            st.multiselect("Filtrar por Método de Mapeo", options=sorted(df_map_FULL.get('Mapped By', []).unique()), key="selected_mapped_by")
        with c3:
            st.radio("Ordenar tabla:", options=["Informe", "ESRS (A-Z)", "Confianza (Alta-Baja)", "Confianza (Baja-Alta)"], horizontal=False, key="map_sort_order") # Vertical

    # Apply the active filter selections to the display DataFrame
    df_map_display_filtered = df_map_display[
        (df_map_display['Tipo'].isin(st.session_state.selected_map_types)) &
        (df_map_display['ESRS'].isin(st.session_state.selected_map_esrs)) &
        (df_map_display['Mapped By'].isin(st.session_state.selected_mapped_by)) &
        (df_map_display['Confianza (%)'] >= st.session_state.min_conf)
    ]
    if not st.session_state.show_no_match:
        df_map_display_filtered = df_map_display_filtered[df_map_display_filtered['ESRS'] != 'NO_MATCH']
    
    # Sort the filtered results according to the user's selection
    if st.session_state.map_sort_order == "Confianza (Alta-Baja)":
        df_map_display_filtered = df_map_display_filtered.sort_values("Confianza (%)", ascending=False)
    elif st.session_state.map_sort_order == "Confianza (Baja-Alta)":
        df_map_display_filtered = df_map_display_filtered.sort_values("Confianza (%)", ascending=True)
    elif st.session_state.map_sort_order == "Informe":
        df_map_display_filtered = df_map_display_filtered.sort_values("informe", ascending=True)
    else:
        df_map_display_filtered = df_map_display_filtered.sort_values("ESRS", ascending=True)
    
    st.info(f"Mostrando {len(df_map_display_filtered)} de {len(df_map_display)} resultados de mapeo.")
    
    cols_to_show = ["informe", "Tipo", "vobj_text", "Texto", "ESRS", "Sub-tema", "Mapped By", "Confianza (%)"]
    cols_to_show = [col for col in cols_to_show if col in df_map_display_filtered.columns]
    
    st.dataframe(df_map_display_filtered[cols_to_show].style.format({"Confianza (%)": "{:.2f}%"}))
    
    @st.cache_data
    def convert_df_to_csv(df_to_convert):
        return df_to_convert[cols_to_show].to_csv(index=False).encode('utf-8')
    csv_map = convert_df_to_csv(df_map_display_filtered)
    st.download_button(label="Descargar resultados de mapeo en CSV", data=csv_map, file_name=f"mapeo_agregado.csv", mime="text/csv")

# =============================================================================
# --- TAB 3: Extraction breakdown ---
# =============================================================================

def render_top_entities(df_data, entity_type, title, column_name='Entidad', top_n=15):
    """Render a top-N bar chart and data table for a given entity type.

    Case normalisation:
    - All entity types except ORG are lowercased before counting (avoids
      'Reporting' / 'report' being treated as distinct entries).
    - ORG entities retain their original capitalisation.
    """
    df_filtered = df_data[df_data['Tipo'] == entity_type]
    
    st.write(f"#### Top {title} ({entity_type})")
    
    if df_filtered.empty:
        st.info(f"No se encontraron entidades de tipo **{entity_type}** en la vista seleccionada.")
    else:
        # Count and normalise entity text before aggregation
        if entity_type == 'ORG':
            # Preserve original capitalisation for organisation names
            texts_to_count = [t.strip() for t in df_filtered['Texto']]
        else:
            # Lowercase all other types to merge case variants (e.g. 'Reporting' and 'reporting')
            texts_to_count = [t.strip().lower() for t in df_filtered['Texto']]
        
        text_counts = Counter(texts_to_count)
        df_top_data = pd.DataFrame(text_counts.most_common(top_n), columns=[column_name, 'Menciones'])
        
        # Build bar chart with rotated labels (-90°) to prevent overlap on long entity names
        chart = alt.Chart(df_top_data).mark_bar().encode(
            x=alt.X(column_name, sort='-y', axis=alt.Axis(labelAngle=-90, title=None, labelLimit=500)), 
            y=alt.Y('Menciones', title='Menciones'),
            tooltip=[column_name, 'Menciones']
        ).properties(
            title=f"Top {top_n} {title}"
        ).interactive()
        
        # Two-column layout: data table on the left, bar chart on the right
        col_table, col_chart = st.columns([1, 2])
        with col_table:
            st.dataframe(df_top_data, width="stretch")
        with col_chart:
            st.altair_chart(chart, width="stretch")
        

with tab3:
    st.subheader(f"Lista Completa de Entidades Extraídas")
    with st.container(border=True):
        st.multiselect("Filtrar por Tipo de Entidad", options=sorted(df_extract_FULL['Tipo'].unique()), key="selected_extract_table_types")
    df_extract_display_filtered = df_extract_display[df_extract_display['Tipo'].isin(st.session_state.selected_extract_table_types)]
    st.info(f"Mostrando {len(df_extract_display_filtered)} de {len(df_extract_display)} entidades extraídas.")
    st.dataframe(df_extract_display_filtered)
    
    st.divider()

# --- SECTION: Universal entity density comparison (dynamic, respects group/individual mode) ---
if st.session_state.selected_view == "Vista Global (Comparativa)":
    st.subheader("⚖️ Comparativa de Densidad por Tipo de Entidad")
    st.info("Muestra el peso relativo de un tipo de entidad específico sobre el total de la extracción para cada informe o grupo.")
    
    # 1. Let the user pick which entity type to compare across reports/groups
    tipos_disponibles = sorted(df_extract_FULL['Tipo'].unique())
    col_sel_c1, col_sel_c2 = st.columns([1, 2])
    
    with col_sel_c1:
        tipo_comparar = st.selectbox(
            "Seleccionar tipo para comparar:", 
            options=tipos_disponibles, 
            index=tipos_disponibles.index('REG') if 'REG' in tipos_disponibles else 0,
            key="selector_tipo_comparativa_universal"
        )
    
    # 2. Resolve the grouping dimension from the current visualisation mode
    main_dim_comp = 'Grupo' if view_mode_group else 'informe'
    df_extract_comp_univ = df_extract_FULL.copy()
    
    # 3. Aggregate: total entities per dimension and entities of the selected type
    total_per_dim = df_extract_comp_univ.groupby(main_dim_comp).size().reset_index(name='Total_General')
    tipo_per_dim = df_extract_comp_univ[df_extract_comp_univ['Tipo'] == tipo_comparar].groupby(main_dim_comp).size().reset_index(name='Count_Tipo')
    
    # 4. Merge totals with type-specific counts and compute the normalised percentage
    merged_comp = pd.merge(total_per_dim, tipo_per_dim, on=main_dim_comp, how='left').fillna(0)
    merged_comp['Porcentaje (%)'] = (merged_comp['Count_Tipo'] / merged_comp['Total_General']) * 100
    
    if not merged_comp.empty:
        merged_comp_sorted = merged_comp.sort_values('Porcentaje (%)', ascending=False)
        
        # 5. Render the sorted bar chart
        comp_chart_univ = alt.Chart(merged_comp_sorted).mark_bar().encode(
            x=alt.X(f'{main_dim_comp}:N', title=main_dim_comp, sort='-y'),
            y=alt.Y('Porcentaje (%):Q', title=f'% de Entidades {tipo_comparar}'),
            color=alt.Color(f'{main_dim_comp}:N', legend=None, scale=alt.Scale(scheme='tableau10')),
            tooltip=[
                main_dim_comp, 
                alt.Tooltip('Count_Tipo', title=f'Nº de {tipo_comparar}'), 
                alt.Tooltip('Total_General', title='Total Entidades'),
                alt.Tooltip('Porcentaje (%)', format='.2f', title=f'% {tipo_comparar}')
            ]
        ).properties(
            title=f"Densidad de {tipo_comparar} por {main_dim_comp}",
            height=400
        ).interactive()
        
        st.altair_chart(comp_chart_univ, use_container_width=True)
    
    st.divider()
# --- END OF UNIVERSAL COMPARISON SECTION ---

    # --- SECTION: Top mentioned entities, broken down by type in individual sub-tabs ---
    st.subheader("🏆 Top Entidades Mencionadas (Desglosado por Tipo)")
    
    # Define one sub-tab per entity type
    tab_vobj, tab_ind, tab_stk, tab_reg, tab_org, tab_gpe, tab_metric, tab_date = st.tabs([
        "VOBJ (Acciones/Metas)", 
        "IND (Indicadores)", 
        "STK (Stakeholders)", 
        "REG (Regulaciones)", 
        "ORG (Organizaciones)",
        "GPE (Localizaciones)",
        "METRIC (Métricas)",
        "DATE (Fechas)"
    ])

    with tab_vobj:
        render_top_entities(df_extract_display, 'VOBJ', 'Acciones / Metas', top_n=10)

    with tab_ind:
        # IND entities are the primary input to the ESRS mapping step, justifying dedicated visibility
        render_top_entities(df_extract_display, 'IND', 'Indicadores Clave')

    with tab_stk:
        render_top_entities(df_extract_display, 'STK', 'Grupos de Interés')
        
    with tab_reg:
        render_top_entities(df_extract_display, 'REG', 'Regulaciones y Estándares')

    with tab_org:
        render_top_entities(df_extract_display, 'ORG', 'Organizaciones / Compañías')
        
    with tab_gpe:
        render_top_entities(df_extract_display, 'GPE', 'Localizaciones Geográficas')

    with tab_metric:
        render_top_entities(df_extract_display, 'METRIC', 'Valores Numéricos')

    with tab_date:
        render_top_entities(df_extract_display, 'DATE', 'Fechas / Periodos', top_n=20)

    # --- END OF TOP ENTITIES SECTION ---