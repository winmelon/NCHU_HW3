"""
Text Preprocessing Module for Spam Classification

This module provides text cleaning, stopword handling, and TF-IDF vectorizer
construction utilities for the spam/ham classification pipeline.

Functions:
    clean_text: Remove noise (URLs, emails, punctuation) and normalize text
    get_stopwords: Return customizable English stopword list
    build_vectorizer: Create configured TF-IDF vectorizer
"""

import re
import string
from typing import List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk

# 確保 stopwords 可用
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords

EN_STOP = set(stopwords.words('english'))

PUNCT_TABLE = str.maketrans('', '', string.punctuation)

def clean_text(s: str, lower: bool = True, remove_digits: bool = False) -> str:
    """
    Clean and normalize text by removing URLs, emails, punctuation, and optionally digits.
    
    Args:
        s: Input text string
        lower: Convert to lowercase if True
        remove_digits: Remove all numeric digits if True
        
    Returns:
        Cleaned text string with normalized whitespace
    """
    if s is None:
        return ""
    t = s
    if lower:
        t = t.lower()
    # 去除網址/Email 的粗略處理
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"\S+@\S+\.\S+", " ", t)
    # 去除標點
    t = t.translate(PUNCT_TABLE)
    # 可選：去數字
    if remove_digits:
        t = re.sub(r"\d+", " ", t)
    # 多重空白壓縮
    t = re.sub(r"\s+", " ", t).strip()
    return t

def get_stopwords(extra: Optional[List[str]] = None) -> List[str]:
    """
    Get English stopwords list with optional custom additions.
    
    Args:
        extra: Additional stopwords to include
        
    Returns:
        List of stopwords
    """
    sw = set(EN_STOP)
    if extra:
        sw.update(extra)
    return list(sw)

def build_vectorizer(ngram=(1,1), min_df=2, max_df=0.9, stop_words='english') -> TfidfVectorizer:
    """
    Build a TF-IDF vectorizer with custom preprocessing and filtering.
    
    Args:
        ngram: N-gram range tuple (min_n, max_n)
        min_df: Minimum document frequency threshold
        max_df: Maximum document frequency threshold (ratio)
        stop_words: Stopwords specification ('english' or custom list)
        
    Returns:
        Configured TfidfVectorizer instance
    """
    return TfidfVectorizer(
        preprocessor=clean_text,
        stop_words=stop_words,
        ngram_range=ngram,
        min_df=min_df,
        max_df=max_df
    )
