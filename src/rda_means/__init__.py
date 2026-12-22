"""RDA-means clustering."""
from .model import RDAMeans, BudgetExceededError, ResourceLimitError
__version__ = '0.4.2'
__all__ = ['RDAMeans', 'BudgetExceededError', 'ResourceLimitError']
