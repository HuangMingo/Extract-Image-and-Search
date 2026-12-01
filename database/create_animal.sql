-- PostgreSQL. One row represents one animal image.
-- Dimensions match app/search/config.py (animal-face-v3).
-- Store FeatureVector.l2_values in the five feature columns.
-- Reference: PDF section 4.3, one central table with separate vector columns.
-- Run in the target database. This creates a new table, not a migration.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE animal (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_path TEXT NOT NULL UNIQUE,
    class_name TEXT,

    hsv_global VECTOR(288) NOT NULL,
    hsv_spatial VECTOR(1152) NOT NULL,
    lbp_spatial VECTOR(160) NOT NULL,
    hog VECTOR(3528) NOT NULL,
    gabor_spatial VECTOR(2048) NOT NULL,
    combined VECTOR(7176),
    pca_features VECTOR(128),
    pca_model_id TEXT,

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    CONSTRAINT animal_pca_model_required CHECK (
        (pca_features IS NULL AND pca_model_id IS NULL)
        OR (pca_features IS NOT NULL AND pca_model_id IS NOT NULL)
    )
);

-- combined is FeatureResult.combined, concatenated in this order:
-- sqrt(0.20)*hsv_global, sqrt(0.15)*hsv_spatial,
-- sqrt(0.10)*lbp_spatial, sqrt(0.25)*hog, sqrt(0.30)*gabor_spatial.
-- Keep combined NULL when the pipeline cannot produce a valid combined vector.
-- pca_features is optional, following the PDF's PCA-128 design.
-- Populate only with output from a fitted 128-component PCA model and record
-- its ID. Queries and stored rows must use the same PCA model.
-- LocalSearchIndex can produce fewer than 128 components on small/low-rank
-- datasets; those vectors cannot be inserted into VECTOR(128) unchanged.
-- VECTOR(n) enforces dimensions and finite elements automatically.
-- Do not create vector HNSW/IVFFlat indexes directly on hog,
-- gabor_spatial or combined: these exceed the 2000-dimension index limit.
-- Optional PCA index (requires pgvector with HNSW support):
-- CREATE INDEX animal_pca_cosine_idx
--     ON animal USING hnsw (pca_features vector_cosine_ops);

-- Parameterized query example ($1 is a 7176-dimensional vector, $2 is Top-K):
-- SELECT id, image_path, class_name,
--        1 - (combined <=> $1::vector(7176)) AS cosine_similarity
-- FROM animal
-- WHERE combined IS NOT NULL AND config_fingerprint = $3
-- ORDER BY combined <=> $1::vector(7176)
-- LIMIT $2;
