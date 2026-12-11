-- Cau truc public.animal theo Bang 3.2, PDF Nhom 20 (trang 5-6).
-- Chay trong database moi; khong thay doi database cu.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE public.animal (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_path TEXT NOT NULL UNIQUE,
    class_name TEXT,
    hsv_global public.vector(288) NOT NULL,
    hsv_spatial public.vector(1152) NOT NULL,
    lbp_spatial public.vector(160) NOT NULL,
    hog public.vector(3528) NOT NULL,
    gabor_spartial public.vector(4096) NOT NULL,
    combined public.vector(9224),
    pca_features public.vector(128),
    pca_model_id TEXT,
    metadata JSONB,
    CONSTRAINT animal_pca_model_required CHECK (
        (pca_features IS NULL) = (pca_model_id IS NULL)
    )
);
