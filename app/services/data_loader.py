import pandas as pd

_base_df = None
_members_df = None
_cities_df = None


def get_products_df() -> pd.DataFrame:
    global _base_df
    if _base_df is None:
        _base_df = pd.read_parquet("data/use/base_products_for_search.parquet")
    return _base_df

def get_members() -> pd.DataFrame:
    global _members_df
    if _members_df is None:
        _members_df = pd.read_parquet("data/use/members_with_shop_info.parquet")
    return _members_df

def get_cities_df() -> pd.DataFrame:
    global _cities_df
    if _cities_df is None:
        _cities_df = pd.read_csv("data/use/cities.csv")  # یا مسیر درست فایل mapping
    return _cities_df