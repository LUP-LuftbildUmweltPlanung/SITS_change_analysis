import geopandas as gpd
import pandas as pd

# Shapefile laden
shp = gpd.read_file(r"/uge_mount/Freddy/harmonic_model/data/pefc/pefc_validation3.shp")
updated = r"/uge_mount/Freddy/harmonic_model/data/pefc/pefc_validation4_updated.shp"
# Neue Spalten year und month erstellen als int16
shp["year"] = pd.NA
shp["month"] = pd.NA

# Liste der Spalten für die Prüfung der ersten Priorität
primary_date_cols = ["green_ed", "ka_nv_ed", "ka_v_ed", "d_ed"]


# Funktion zum Extrahieren von Jahr und Monat
def extract_year_month(value, fmt="%Y-%m-%d"):
    if pd.notna(value):
        try:
            dt = pd.to_datetime(value, format=fmt, errors="coerce")
            if pd.notna(dt):
                return dt.year, dt.month
        except:
            pass
    return None, None


# Iteriere über alle Zeilen
for idx, row in shp.iterrows():
    year, month = None, None

    # 1. Prüfe primary_date_cols
    for col in primary_date_cols:
        year, month = extract_year_month(row[col])
        if year is not None:
            break

    # 2. Prüfe end_date, falls noch kein Wert
    if year is None:
        year, month = extract_year_month(row.get("end_date"))

    # 3. Prüfe Dat_Ernte
    if year is None:
        val = row.get("Dat_Ernte")
        if pd.notna(val) and val != "k.A.":
            year, month = extract_year_month(val, fmt="%d.%m.%Y")
            if year is not None:
                shp.at[idx, "dsc"] = "KA"

    # 4. Prüfe Dat_braun
    if year is None:
        val = row.get("Dat_braun")
        if pd.notna(val) and val != "k.A.":
            year, month = extract_year_month(val, fmt="%d.%m.%Y")
            if year is not None:
                shp.at[idx, "dsc"] = "D"

    # Werte einfügen
    if year is not None:
        shp.at[idx, "year"] = year
        shp.at[idx, "month"] = month

# Datentyp int16 erzwingen
shp["year"] = shp["year"].fillna(-9999).astype("int32")
shp["month"] = shp["month"].fillna(-9999).astype("int32")

# Shapefile speichern
shp.to_file(updated)