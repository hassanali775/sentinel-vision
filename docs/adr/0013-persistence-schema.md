# ADR-0013: Persistence schema and repository boundary

- Status: Proposed
- Date: 2026-10-07
- Depends on: ADR-0001 (deterministic state), ADR-0011 (entity identity), ADR-0012 (incident state machine)

## Context

Phases 1 and 2 produce tracking records, events and incidents that exist only in memory. The proposal (Sections 6, 7 and 9) requires PostgreSQL to persist authorized-person information, camera information, tracking and movement records, events, incidents, guard responses, alarm events, escalation records and audit logs, and requires an auditable history. The FastAPI layer (next milestone) needs to read this data without touching the pipeline.

The proposal scopes the system to a single fixed camera, so this ADR targets that scope and does not pre-build multi-camera or event-sourcing machinery.

## Decision

### 1. Domain and persistence stay separate

The frozen dataclasses (`Incident`, `Event`, `EntityObservation`) remain the contracts and the only place business invariants live. `db/models.py` holds plain SQLAlchemy 2.0 classes with no behaviour and no domain imports. `db/mappers.py` converts both ways:

- `to_domain(row)` always goes through the real dataclass constructor, so a corrupt row raises at load time instead of producing a half-valid object (ADR-0001).
- The domain package never imports `db`.
- Each contract has a round-trip test: domain object to row to domain object is equal to the original.

### 2. Tables

| Table | Purpose |
| --- | --- |
| `cameras` | Camera information |
| `runs` | One monitoring session (video file or stream); config snapshot for replay |
| `authorized_persons` | Whitelist entries (identity Option A); no biometric data |
| `tracked_entities` | One row per tracker-minted entity per run; PK `(run_id, entity_id)` |
| `entity_observations` | One row per entity per frame in any lifecycle state (VISIBLE, OCCLUDED, PREDICTED, LOST, RETIRED); box columns NULL for LOST |
| `events` | Zone intrusions and proximity hazards (a span: open, then closed); `entity_ids` stored as `entity_id` + `other_entity_id` |
| `incidents` | Incident state, entity, triggering event type and lifecycle frame ids; optional correlation to an `events` row |
| `guard_responses` | Guard actions reported through the out-of-band hooks |
| `alarm_events` | Alarm activation and deactivation |
| `audit_logs` | Append-only record of significant actions |

`authorized_persons`, `entity_observations` and `alarm_events` are additions to the minimal list: the proposal's database scope names authorized-person information, movement records and alarm events explicitly. Escalation records are the incident's `escalated_frame` plus an `audit_logs` row, because escalation carries no extra attributes yet (see section 8).

### 3. Everything is scoped by run

`frame_id` and `entity_id` are only meaningful inside one run, and entity ids are tracker-minted and fragment (ADR-0012 section 7). Therefore:

- Tables carrying either id also carry `run_id`.
- Entity references are composite `(run_id, entity_id)` foreign keys. No table references a bare `entity_id`.
- `authorized_persons` link to `tracked_entities` through a nullable column that stays empty until the binding mechanism exists. Persistence introduces no new identity guarantees.
- The domain `incident_id` is minted from 0 in open order within a run, so it is stored as `incident_no`, unique per run; the surrogate `incidents.id` is the global key the API will expose.
- The `Incident` contract carries `entity_id` and `triggering_event_type` but no reference to a specific `Event`. `incidents.trigger_event_id` is therefore nullable correlation metadata set by the repository when the caller knows the event; the mapper neither writes nor reads it.

### 4. Incident integrity is enforced twice

The dataclass is authoritative. The database carries CHECK constraints as a backstop so a bug or manual edit cannot persist an impossible incident:

- `state` is one of the six states.
- Presence shape: each lifecycle frame column is non-null exactly when the incident has passed through that state. `RESOLVED` has two legal shapes, one per path (respond path, alarm and escalate path).
- Path ordering: `opened <= guard_notified <= responded | alarm <= escalated <= resolved`, one constraint per edge. NULL operands pass a CHECK in PostgreSQL; the shape constraint covers presence.

`entity_observations` constrains the state values, non-negative ids, one row per `(run_id, entity_id, frame_id)`, the box being NULL exactly when the state is LOST, and a present box being strictly ordered (`x_min < x_max`, `y_min < y_max`). These last two are inferred from the tracker's usage and ADR-0006 and are confirmed or corrected by the parity test. States are stored by member name. An entity re-linked after retiring keeps its `entity_id` (ADR-0011), so one entity's rows can include a RETIRED observation followed by later ones; `tracked_entities.first_seen_frame` / `last_seen_frame` span observations in any state. `captured_at` is repository-set metadata (live-stream capture time), not part of the contract.

`events` carries the equivalent constraints from the `Event` contract: type and status values, non-negative ids, `PROXIMITY_HAZARD` has a second entity and no zone while `ZONE_INTRUSION` has one entity and a non-blank zone, and `closed_frame_id` is NULL exactly when `OPEN` and strictly greater than `opened_frame_id` when `CLOSED`. The `(min_id, max_id)` entity order is a convention, not validated by the contract, so it is not constrained in the database either. A unique index on the event's natural key `(run_id, event_type, entity_id, other_entity_id, zone_name, opened_frame_id)` lets the repository update an event in place when it closes.

Any change to the `Incident` or `Event` invariants must change the dataclass, the rule tables and constraints in `db/models.py`, and the migration in the same PR. A parity test enforces this against a real PostgreSQL: it builds every state x null-pattern x frame-ordering combination for incidents (about 2,900 cases) and a grid of field combinations for events (1,200 cases), and the dataclass constructor and the database must agree on accept versus reject. Round-trip tests persist every valid case and compare the reloaded domain object to the original. Mutating a constraint (dropping an ordering edge, loosening the closed-frame rule, allowing blank zone names) makes the parity test fail.

### 5. Foreign keys never cascade

All foreign keys use `ON DELETE RESTRICT`. The records are an audit trail; deleting a run or incident must be an explicit, deliberate act, not a side effect.

### 6. Repository boundary

- Interfaces are `typing.Protocol` classes in `db/ports.py` and import only domain types. The SQLAlchemy implementations live in `db/repositories.py`. Callers (pipeline, later FastAPI) depend on the Protocols.
- Synchronous SQLAlchemy 2.0 sessions. A repository receives a `Session` and never commits; the caller owns the transaction.
- Every mutating call runs in a SAVEPOINT. A failed call rolls back only its own work, leaves the caller's earlier work and the session usable, and raises `PersistenceError` (`db/errors.py`) with the database error as `__cause__`. `MappingError` is a `PersistenceError`. Nothing is swallowed; what to do on failure (retry, fail safe, stop the run) is the caller's decision, consistent with the proposal's fail-safe requirement.
- `add_observations(run_id, observations)` rejects a duplicate `(entity_id, frame_id)` inside the batch before writing, then in one savepoint upserts each entity's `tracked_entities` row (`first_seen_frame = LEAST(...)`, `last_seen_frame = GREATEST(...)`, entity ids sorted for consistent lock order) and inserts the observations. A duplicate against stored rows fails the whole batch and leaves the entity range unchanged. Replaying the same frames into the same run is an error, not a silent skip; a replay uses a new run.
- `save_event(run_id, event)` identifies an event by its natural key (type, entities, zone, opened frame) and allows exactly three outcomes: insert (OPEN or already CLOSED), no-op when identical to the stored event, and OPEN to CLOSED, which updates the row in place and returns the same id. Reopening, or closing on a different frame than the stored close, raises `PersistenceError`. The row is locked (`SELECT ... FOR UPDATE`) while it is compared; a concurrent first insert is caught by the unique index and surfaces as `PersistenceError`.
- `save_incident(run_id, incident, trigger_event_id=None)` identifies an incident by `(run_id, incident_id)`. Allowed outcomes: insert in any valid state (the pipeline may save once per frame after several synchronous transitions); no-op when identical; or a forward step. A forward step keeps `entity_id` and `triggering_event_type`, keeps every already-recorded frame id unchanged, and records at least one more. Because the lifecycle shapes are nested along each path and the two branches are mutually exclusive, that rule is exactly "moved forward on the same path" and also permits several transitions in one save. Going backwards, switching branch, rewriting a recorded frame, or changing the entity or trigger type raises `PersistenceError` and leaves the row untouched.
- `trigger_event_id` is optional correlation, set by the caller (the `Incident` contract carries no event reference). When given, it must name an event in the same run, of the incident's triggering event type, that involves the incident's entity; once set it cannot change, and it can be attached on a later save. The same-entity rule is an integrity check on our own data model, not a domain fact; relax it if the event engine ever opens incidents about an entity outside the event.
- Ordering contract for the pipeline: persist a frame's observations, then its events, then its incidents. Events and incidents reference `tracked_entities`, and the foreign key rejects a row for an entity with no observations.
- The repositories use PostgreSQL features (`ON CONFLICT`, `FOR UPDATE`) and are not SQLite-compatible, matching the decision to test against a real PostgreSQL.
- Whether observation writes stay inline or move behind a queue is deferred until measured. At the current 4 to 8 FPS on CPU, inference is the bottleneck, and a few inserts per frame are not.

### 7. Environment and migrations

- Local PostgreSQL with its data directory on `D:` (C: space is limited).
- Alembic from the first migration; connection URL from `SENTINEL_DATABASE_URL`.
- Tests run against a real PostgreSQL test database, not SQLite: CHECK constraints, JSONB and timestamp behaviour differ.
- Docker is part of the proposal's deployment stack and is not required for local development.

### 8. Deferred / known limitations

- **Authorized-person binding:** how a tracker-minted entity becomes bound to an enrolled identity is deferred (ADR-0012 section 7).
- **Escalation attributes:** if the escalation procedure gains data of its own (who was notified, by what channel), it gets its own table with the notification work.
- **Users and guards:** guards are recorded by name only. Authenticated users and roles (proposal Security requirement) arrive with the FastAPI layer.
- **Privacy and retention:** `entity_observations` is movement data. A retention policy (proposal Privacy requirement) is not decided here.
- **Audit append-only enforcement:** by convention (repository exposes insert only). Database-level enforcement (revoked UPDATE/DELETE privileges) is deferred.
- **Event correlation:** `trigger_event_id` is optional because the contract does not carry it, so nothing guarantees every incident is correlated. Making it mandatory requires the state machine to receive the event it opens from. An association table for several events per incident is added only if the workflow needs it.
- **Unicode whitespace:** the database rejects blank zone names using the POSIX space class; Python's `str.strip` also strips some Unicode spaces the database may accept. The mapper path always validates through the dataclass, so this only affects hand-written rows.
- **`EntityObservation` constraints:** the box-presence and strict-ordering rules are inferred, not read from the contract. Run the parity test against the real contract before relying on them.

## Consequences

- The schema covers the proposal's database scope without adding an event store.
- Impossible incidents are rejected at both the domain and the database.
- Replaying a run produces rows that can be compared directly against a previous run.
- The cost is lockstep maintenance of the dataclass, the models and the migrations, which the parity test makes visible instead of silent.