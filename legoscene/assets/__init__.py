"""Local asset registration and structured discovery."""

from .catalog import AssetCatalog
from .models import AssetManifest, AssetQuery, AssetRecord, RetrievalResult

__all__ = ["AssetCatalog", "AssetManifest", "AssetQuery", "AssetRecord", "RetrievalResult"]
