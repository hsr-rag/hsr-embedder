-- Applied atomically by the operator's "db upgrade" command.
CREATE SCHEMA hsr_embedding;
REVOKE ALL ON SCHEMA hsr_embedding FROM PUBLIC;

CREATE TABLE hsr_embedding.schema_version (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    version integer NOT NULL,
    installed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
INSERT INTO hsr_embedding.schema_version (version) VALUES (1);

CREATE TABLE hsr_embedding.indexes (
    alias text PRIMARY KEY,
    owner uuid,
    generation bigint NOT NULL DEFAULT 0,
    expires_at timestamptz,
    active text,
    pending text,
    switched_at timestamptz,
    CHECK ((owner IS NULL) = (expires_at IS NULL)),
    CHECK (active IS DISTINCT FROM pending OR pending IS NULL)
);

CREATE TABLE hsr_embedding.collections (
    alias text NOT NULL REFERENCES hsr_embedding.indexes(alias),
    name text NOT NULL,
    version text NOT NULL,
    profile text NOT NULL,
    publication jsonb NOT NULL,
    verified boolean NOT NULL DEFAULT false,
    dirty_pages bigint[] NOT NULL DEFAULT '{}',
    retired_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (alias, name),
    CHECK (name IN (alias || '_blue', alias || '_green')),
    CHECK (NOT verified OR cardinality(dirty_pages) = 0)
);

-- Store the immutable source descriptor for routing and media, even for zero-chunk pages.
-- Each packed record contains 16 bytes of UUID, 32 of text SHA-256 and 32 of payload SHA-256.
CREATE TABLE hsr_embedding.pages (
    alias text NOT NULL,
    collection text NOT NULL,
    page_id bigint NOT NULL CHECK (page_id > 0),
    entry jsonb NOT NULL,
    records bytea NOT NULL,
    PRIMARY KEY (alias, collection, page_id),
    FOREIGN KEY (alias, collection) REFERENCES hsr_embedding.collections(alias, name),
    CHECK (octet_length(records) = 80 * (entry->'counts'->>'chunks')::integer)
);

REVOKE ALL ON ALL TABLES IN SCHEMA hsr_embedding FROM PUBLIC;
