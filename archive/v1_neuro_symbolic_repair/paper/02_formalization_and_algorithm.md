# Formal Definitions & Dependency-Aware Neuro-Symbolic Repair Algorithm

This document locks the mathematical notation, restricted JSON task DSL, three-state decapping model, state provenance, four-tuple dependency contract $D(p)$, lazy frontier verification, Algorithm 1 pseudocode, and exact baseline architectural boundaries synchronized with `WebAR_NeuroSymbolic_Research_Proposal.docx` (v1.0). Every mathematical symbol maps 1-to-1 to `schemas/*.schema.json` and `src/webar_ns/`.

---

## 1. Symbol Table & Code Mapping

| Math Symbol | Meaning | JSON / Python Field (`src/webar_ns/`) |
| :--- | :--- | :--- |
| $\mathcal{S}_t$ | Dual-world state at step $t$ | `DualWorldState` |
| $\mathcal{S}_t^{\text{real}}$ | Physical workspace snapshot (camera-observed) | `DualWorldState.real_snapshot` (`RealSceneSnapshot`) |
| $\mathcal{S}_t^{\text{sim}}$ | Virtual rehearsal state (robosuite/MuJoCo) | `DualWorldState.sim_state` (`VirtualExecutionState`) |
| $T^{\text{cam}\leftarrow\text{world}}_t$ | Camera extrinsics relative to world frame | `DualWorldState.camera_pose_world` (`Pose3D`) |
| $v_t \in \mathbb{N}_0$ | Monotonic world state version | `DualWorldState.version` |
| $\text{src}$ | Provenance of state value | `StateSource` (`observed` / `simulated` / `unknown`) |
| $\text{cap}$ | Interpretable task-level cap state | `CapState` (`attached` / `loose` / `detached`) |
| $g \in \mathcal{G}$ | Spatial instruction & binding record | `SpatialInstructionRecord` |
| $\tau_{\text{bind}}$ | Binding polymorphism type | `SpatialInstructionRecord.binding_type` (`BindingType`) |
| $\sigma$ | Dynamic selector specification | `SpatialInstructionRecord.selector` (`SelectorSpec`) |
| $\pi_{\text{sel}}$ | Selection policy (`satisficing` / `optimal_order`) | `SelectorSpec.selection_policy` (`SelectionPolicy`) |
| $\mathcal{F}_{\text{ref}}$ | Reference coordinate frame | `SpatialInstructionRecord.reference_frame` |
| $\tau_{\text{time}}$ | Binding evaluation timing | `SpatialInstructionRecord.binding_time` (`BindingTime`) |
| $\omega_{\text{scope}}$ | Instruction applicability scope & TTL | `SpatialInstructionRecord.scope` (`ScopeSpec`) |
| $\text{allow\_sub}$ | Explicit target substitution permission | `SpatialInstructionRecord.allow_substitution` |
| $\nu_g$ | Monotonic instruction revision version | `SpatialInstructionRecord.version` |
| $\mathcal{P}$ | Restricted neuro-symbolic task program | `TaskProgram` |
| $p \in \mathcal{P}$ | Task program fragment (step / branch / loop) | `ProgramFragment` |
| $D(p)$ | Four-tuple dependency footprint of fragment $p$ | `DependencyTuple` |
| $D_{\text{intent}}(p)$ | Intent, version & scope dependencies | `DependencyTuple.d_intent` (`list[IntentDep]`) |
| $D_{\text{binding}}(p)$ | Role binding & selector dependencies | `DependencyTuple.d_binding` (`list[BindingDep]`) |
| $D_{\text{geometry}}(p)$ | Frame-relative pose & swept-corridor dependencies | `DependencyTuple.d_geometry` (`list[GeometryDep]`) |
| $D_{\text{state}}(p)$ | Pre/post state, negative footprints & provenance | `DependencyTuple.d_state` (`list[StateDep]`) |
| $\text{Evidence}(p)$ | Verification state & validator config hash | `VerificationEvidence` (`VerificationStatus`) |
| $\theta_{\text{full}}$ | Blast-radius threshold for full replan fallback | Ratio $\lvert P_{\text{sub}} \rvert / \lvert \mathcal{P}_{\text{rem}} \rvert$ |

---

## 2. Video-See-Through WebAR Dual-State Model & Provenance

At discrete event step $t$, the system maintains a dual state tuple:

$$\mathcal{S}_t = \langle \mathcal{S}_t^{\text{real}},\ \mathcal{S}_t^{\text{sim}},\ T^{\text{cam}\leftarrow\text{world}}_t,\ v_t \rangle$$

### State Provenance (`StateSource`)
Every physical or simulated object state explicitly records its provenance:
$$\text{StateSource} \in \{\texttt{observed},\ \texttt{simulated},\ \texttt{unknown}\}$$
- Physical objects in $\mathcal{S}_t^{\text{real}}$ carry `state_source = "observed"` (or `"unknown"` under occlusion/loss of marker identity, prompting re-selection rather than silent guessing).
- Virtual rehearsal objects in $\mathcal{S}_t^{\text{sim}}$ carry `state_source = "simulated"`.
- **No Optimistic LLM Effect Assumption**: Emitting a `decap` skill in JSON never updates `cap_state` to `detached` by itself; the simulator must report observed physical kinematics (`cap_rel_angle_rad`, `cap_axial_disp_m`) to establish `cap_state == "detached"`.

### Round-Boundary Sync Invariant
1. **Camera-Update Isolation**: Updating $T^{\text{cam}\leftarrow\text{world}}_t$ updates WebAR projection/registration only; it **never** mutates $\mathcal{S}_t^{\text{sim}}$ or marks program fragments dirty.
2. **Virtual-Physical Decoupling**: Virtual robot execution mutates $\mathcal{S}_t^{\text{sim}}$ without altering $\mathcal{S}_t^{\text{real}}$; subsequent camera frames never snap virtual tubes back to unmoved physical positions.
3. **Explicit Resync**: $\mathcal{S}^{\text{sim}}$ resynchronizes from $\mathcal{S}^{\text{real}}$ only at round boundaries via `real_resync`.

---

## 3. Spatial Instruction Semantics & Explicit-Target Non-Substitution

$$g = \langle \text{id},\ \tau_{\text{bind}},\ \sigma,\ \mathcal{F}_{\text{ref}},\ \tau_{\text{time}},\ \omega_{\text{scope}},\ \text{allow\_sub},\ \kappa_{\text{constraint}},\ \nu_g,\ \text{status} \rangle$$

- **Binding Polymorphism** ($\tau_{\text{bind}}$): `object_id` (follows object identity across swaps), `slot_role` (tracks a rack slot position), `dynamic_selector` (re-evaluates $\sigma$ according to $\pi_{\text{sel}} \in \{\texttt{satisficing}, \texttt{optimal\_order}\}$), `zone_constraint` (3D AABB region in $\mathcal{F}_{\text{ref}}$).
- **Reference Frame** ($\mathcal{F}_{\text{ref}} \in \{\texttt{world}, \texttt{table}, \texttt{rack:<id>}, \texttt{station:<id>}, \texttt{object:<id>}\}$): rigid rack motion transforms the frame pose while leaving rack-local poses intact.
- **Binding Timing** ($\tau_{\text{time}} \in \{\texttt{at\_confirm}, \texttt{per\_execution}\}$): ordinary WebAR clicks default to `at_confirm`; dynamic selection rules use `per_execution`.
- **Scope Lifecycle** ($\omega_{\text{scope}} = \langle \text{level}, \text{target\_ref}, \text{ttl} \rangle$): `single_item` (expires on item completion or `batch_advance`), `current_batch`, `persistent_class`.
- **Substitution Rule (`allow_substitution`)**:
  - `"Place in any empty slot in RackOut"` $\implies \pi_{\text{sel}} = \texttt{satisficing}, \text{allow\_substitution} = \texttt{true}$ (symbolic recovery may pick another valid slot).
  - `"Place T2 specifically in RackOut.B2"` $\implies \tau_{\text{bind}} = \texttt{slot\_role}, \text{allow\_substitution} = \texttt{false}$ (if `B2` is occupied, recovery **must not** silently substitute `B3`; must escalate to `TIER4_CLARIFY_USER`).

---

## 4. Restricted JSON Task Program DSL & Three-State Decapping

A `TaskProgram` $\mathcal{P}$ composes `skill_step` (over 11 skills), `conditional_branch`, and `batch_loop` (with scoped `item_overrides`) over typed predicates $\Pi$:
- `gripper_empty`, `holding`, `reachable`, `path_collision_free`, `slot_empty`, `slot_occupied`, `tube_capped`, `tube_cap_loose`, `tube_uncapped`, `tube_clamped`, `tube_unclamped`, `in_fixture`, `custom_unverified`.

### Interpretable Task-Level Decapping Model
To study multi-stage verification without brittle MuJoCo thread-friction tuning, tube caps follow a three-state model:
$$\text{CapState} \in \{\texttt{attached},\ \texttt{loose},\ \texttt{detached}\}$$
verified via simulated relative rotation `cap_rel_angle_rad` and axial displacement `cap_axial_disp_m`. A partial rotation leaves `cap_state = "loose"` (`tube_cap_loose`), triggering conditional retry or `BufferZone` fallback rather than blindly marking the step succeeded.

---

## 5. Four-Tuple Dependency Representation $D(p)$ & Evidence Lifecycle

$$D(p) = \langle D_{\text{intent}}(p),\ D_{\text{binding}}(p),\ D_{\text{geometry}}(p),\ D_{\text{state}}(p),\ \text{footprint\_complete}(p) \rangle$$

- **$D_{\text{intent}}(p)$**: `(instruction_id, instruction_version, scope_id, constraint_hash)`.
- **$D_{\text{binding}}(p)$**: `(role_var, instruction_id, binding_type, selection_policy, candidate_set_spec, ordering_key, bound_entity_id)`.
- **$D_{\text{geometry}}(p)$**: `(frame_id, frame_pose_hash, target_pose_in_frame, swept_corridor_aabb, avoid_zone_ids)`.
- **$D_{\text{state}}(p)$**: `(predicate, region_or_entity, expected_value, required_source)`. Tracks negative footprints (`slot_empty(RackOut.B2) = true`, `required_source = "simulated"`).

### Verification Status & Conservative Fallback
Each fragment's `VerificationEvidence` carries:
$$\text{status} \in \{\texttt{unverified},\ \texttt{verified},\ \texttt{stale\_pending\_reverify},\ \texttt{failed}\}$$
plus `verified_at_world_version`, `verified_at_instruction_versions`, and `validator_config_hash`.
- A dependency change transitions `status` from `verified` to `stale_pending_reverify` — meaning *"must re-check before execution"*, **not** *"fact is false"* and **not** *"safe to skip checking"*.
- **Conservative Fallback Invariant**: If any predicate in $\text{Pre}(p) \cup \text{Eff}(p) \cup \{\text{Cond}(p)\}$ is `custom_unverified`, `footprint_complete` **must** be `false`, forbidding silent reuse.

---

## 6. Algorithm 1: Dependency-Aware Incremental Repair with Lazy Frontier Verification

```text
Algorithm 1: DependencyAwareRepair(S, P, G, e)
Input : Dual state S, TaskProgram P, Active instructions G, Incoming event e
Output: Updated program P', RepairTier tau, ValidityReports R, CostBreakdown C

1.  if e.type == camera_move then
2.      S.T_cam <- e.payload.camera_pose_world
3.      return (P, TIER0_DISPLAY_ONLY, [], C_display)

4.  (S, G, expired_scopes) <- ApplyEventAndScopeLifecycle(S, G, e)  // v <- v + 1
5.  P_rem <- { p in P | p.execution_status in {pending, running} }

6.  // Step A: Typed dependency closure -> mark stale_pending_reverify (NO eager global check)
7.  dirty_map <- DependencyClosure(P_rem, S, G, expired_scopes)
8.  for each p in P_rem where dirty_map[p] != empty or not p.dependencies.footprint_complete do
9.      p.verification_evidence.status <- stale_pending_reverify
10.     if geometry in dirty_map[p] then
11.         UpdateFrameRelativeTarget(p, S)                  // Tier 1 frame transform

12. // Step B: Lazy Frontier Re-Verification (only verify the next executable frontier F)
13. F <- NextExecutableFrontier(P_rem, dirty_map)
14. if HasAmbiguityOrExplicitConflict(G, F) then             // Enforces allow_substitution == False
15.     return (P, TIER4_CLARIFY_USER, R, EmitClarification(G, F))

16. highest_tier <- TIER1_PARAM_GEOM_UPDATE
17. for each p in F do
18.     (legal, compl, adeq) <- CheckThreeLevels(p, S, G)
19.     R.append(ValidityReport(p.id, legal, compl, adeq, dirty_map[p]))
20.     if adeq and not compl then
21.         e_new <- RebindByPolicy(p, S, G)
22.         if e_new is not None and CheckLevel1(p[e_new], S) then
23.             ApplyRebinding(p, e_new); MarkVerified(p, S, G)
24.             highest_tier <- max(highest_tier, TIER2_SYMBOLIC_REBIND)
25.         else mark p as structural_gap
26.     else if adeq and compl and not legal then
27.         if TryBoundedSymbolicRepair(p, S, G) then          // Only substitutes if allow_substitution==True
28.             MarkVerified(p, S, G)
29.             highest_tier <- max(highest_tier, TIER3_SYMBOLIC_REPAIR)
30.         else mark p as structural_gap
31.     else if not adeq then
32.         if CanResolveViaScopedOverride(p, G, expired_scopes) then
33.             ApplyScopedOverride(p, G); MarkVerified(p, S, G)
34.             highest_tier <- max(highest_tier, TIER1_PARAM_GEOM_UPDATE)
35.         else mark p as structural_gap

36. // Step C: Subgraph LLM patch or blast-radius full replan fallback
37. P_sub <- ConnectedSubgraph(P_rem, { p | p marked structural_gap })
38. if P_sub == empty then return (P, highest_tier, R, C)
39. if |P_sub| / max(1, |P_rem|) > theta_full then
40.     return (LLMAdapter.FullReplan(S, G, P_done), TIER6_LLM_FULL_REPLAN, R, C)

41. v_call <- S.version
42. ctx <- ExtractBoundaryContext(P_sub, BoundaryContracts(P_sub, P_rem \ P_sub), RelevantInstr(G, P_sub))
43. P_patch <- LLMAdapter.PatchSubgraph(ctx)
44. if SchemaValid(P_patch) and InterfaceContractsMatch(P_patch, P_rem \ P_sub) then
45.     if S.version != v_call and not ReverifySubgraph(P_patch, S, G) then
46.         return FallbackFullReplan(S, G, P_done)
47.     P' <- SpliceSubgraph(P, P_sub, P_patch)
48.     MarkVerified(P_patch, S, G)
49.     return (P', TIER5_LLM_LOCAL_PATCH, R, C)
50. return FallbackFullReplan(S, G, P_done)
```

### Four Mandatory Execution Constraints (Proposal §5)
1. **Shared Safety Gate**: All methods pass through the same pre-action precondition gate before skill execution.
2. **Entry/Exit Contract Match**: Patched subgraphs must match the entry preconditions and exit effects required by preserved upstream/downstream fragments.
3. **Optimistic Concurrency Version Check**: If $v_t$ changes while awaiting an LLM patch ($v_{\text{now}} \neq v_{\text{call}}$), the patch cannot be committed without re-verification.
4. **Explicit-Target Non-Substitution**: When `allow_substitution = false`, deterministic recovery cannot reroute to an alternate slot; conflicts escalate to `TIER4_CLARIFY_USER`.

---

## 7. Exact Architectural Separation: B1–B4 vs. Full Method

| Method ID | LLM | Local Repair | 4-Tuple $D(p)$ | Policy $\pi_{\text{sel}}$ | Scope $\omega_{\text{scope}}$ | Frame-Rel Geom | Neg & Corridor | Lazy Frontier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B1_PARAM_BT`** | No | No | No | Yes | Yes | Yes | Yes | No |
| **`B2_EVENT_FULL_REPLAN`** | Yes | No | No | No | No | No | No | No |
| **`B3_PLAIN_SEMANTIC_CACHE`** | Yes | No | No | No | No | No | No | No |
| **`B4_INCREMENTAL_CAUSAL_REPAIR`** | Yes | Yes | **No** | **No** | **No** | **No** | Yes | **No** |
| **`FULL_DEPENDENCY_AWARE_NS`** | Yes | Yes | **Yes** | **Yes** | **Yes** | **Yes** | Yes | **Yes** |

### Worked Event Trace Including Explicit-Target Conflict (Proposal §6)
1. **`camera_move`**: `TIER0_DISPLAY_ONLY` — projection updates, zero re-verification.
2. **`rack_rigid_translate` (`RackOut`)**: `TIER1_PARAM_GEOM_UPDATE` — frame pose hash updates, rack-local target preserved (`B4` dirties world-frame predicates).
3. **`slot_occupancy_change` (`RackOut.B1` freed while `B2` chosen)**: under `satisficing`, `B2` stays Level-1 legal & Level-2 compliant (`TIER1_PARAM_GEOM_UPDATE`); under `optimal_order`, `TIER2_SYMBOLIC_REBIND` switches to `B1` with 0 LLM tokens.
4. **`user_exception_revision` (`T2 keep cap`, `single_item`)**: activates `item_overrides["T2"]`, leaving `T1`/`T3` untouched; expires cleanly on `batch_advance`.
5. **`user_param_revision` (`"T2 must go to RackOut.B2"` with `allow_substitution=False` while `B2` is occupied)**: triggers `TIER4_CLARIFY_USER` rather than substituting `B3`.
6. **`user_structural_revision` (insert cap-check retry branch)**: exceeds `B1` template capacity $\implies$ `TIER5_LLM_LOCAL_PATCH` splices verified subgraph with optimistic version check.
