"""Compatibility shim for pickled models that reference a top-level `preprocess` module.

Many saved pipelines reference functions by their module path. If a model was
trained with `src.preprocess.clean_text` or `preprocess.clean_text`, unpickling
on Streamlit Cloud can fail if that module path isn't importable. This shim
re-exports all symbols from `src.preprocess` so both import paths work.
"""

from src.preprocess import *  # re-export everything

# Optional: define __all__ to be explicit (imports all names from src.preprocess)
try:
    __all__ = src.preprocess.__all__  # type: ignore
except Exception:
    # fallback: export common helpers
    __all__ = [
        'clean_text', 'get_stopwords', 'build_vectorizer'
    ]
