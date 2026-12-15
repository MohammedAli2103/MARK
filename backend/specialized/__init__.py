"""
Specialized information retrieval modules for Mark.
"""

from backend.specialized.weather import OpenMeteoWeatherService, weather_service
from backend.specialized.technical_docs import TechnicalDocsResolver, technical_docs_resolver

__all__ = [
    "OpenMeteoWeatherService",
    "weather_service",
    "TechnicalDocsResolver",
    "technical_docs_resolver",
]
