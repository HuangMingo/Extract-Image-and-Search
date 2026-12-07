FROM pgvector/pgvector:pg18
COPY database/init/ /docker-initdb.d/