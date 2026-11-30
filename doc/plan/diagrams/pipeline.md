```mermaid
%%{init: {"theme": "default", "themeVariables": {"background": "#ffffff"}}}%%
flowchart TD
    %% ---------------- configuration ----------------
    subgraph CFG["0 · Configuration"]
        JSON["configs/*.json<br/>sampling · run_settings · mse.runtime"]
        READ["workload/config.py<br/>read_config → WorkflowConfig<br/>strict schema + support checks"]
        PREP["mse_interface/prepare.py<br/>isolated build → .runtimes/&lt;variant&gt;"]
        JSON --> READ
        PREP -.->|"MSERuntime: dir + SHA-256"| READ
    end

    %% ---------------- sampling ----------------
    subgraph SMP["1 · Sampling  (sampling/)"]
        ENG{"sampling.engine"}
        PS["phase_space<br/>PhaseSpaceSampler<br/>distributions.py"]
        POP["population<br/>MoeDiStefanoPopulation + PopulationSampler<br/>weighted / ImportanceMoments"]
        subgraph CS["CompanionSampler  (companions.py)"]
            PRIM["primary: Fixed / PowerLaw → m1"]
            CENG{"companion engine"}
            EMP["EmpiricalCompanions<br/>internal Moe&amp;DiStefano fits"]
            MOE["MoeMultsCompanions<br/>../MoeMults/best_fits.py"]
            CON{"construction"}
            COM["common_primary<br/>2 draws vs m1, sort by P<br/>m2=q1·m1, m3=q2·m1"]
            SEQ["sequential_inner_mass<br/>draw vs m1 → m2<br/>draw vs m1+m2 → m3"]
            KEP["Kepler: a_in(m1+m2), a_out(m1+m2+m3)<br/>+ angles, χ_BH"]
            PRIM --> CENG
            CENG --> EMP --> CON
            CENG --> MOE --> CON
            CON --> COM --> KEP
            CON --> SEQ --> KEP
        end
        ENG --> PS
        ENG --> POP
        ENG --> PRIM
    end

    %% ---------------- sampling checker ----------------
    subgraph CHK["2 · Sampling checker  (t = 0)"]
        LIM["TripleLimits<br/>P_in, P_out, q_in, q_out_ref, m1–m3,<br/>m3 &lt; m1, optional i_mut window"]
        MA["dynamically_stable<br/>Mardling–Aarseth 2001<br/>physics/stability.py"]
        LIM --> MA
    end

    READ --> ENG
    PS --> LIM
    POP --> LIM
    KEP --> LIM
    MA -->|"reject → redraw<br/>(≤ max_attempts)"| ENG

    %% ---------------- workload ----------------
    subgraph WL["3 · Workload  (workload/manifest.py, generate.py)"]
        MAN["create_workload<br/>bhns_scatter_data/workloads/&lt;name&gt;/<br/>cases + seeds + sampler describe() + run_settings"]
    end
    MA -->|accepted| MAN

    %% ---------------- MSE evolution ----------------
    subgraph EVO["4 · MSE evolution"]
        BATCH["workload/batch.py run_batch<br/>serial, 1 subprocess / case,<br/>timeout, lock, batch_status.json, logs/"]
        RUN["workload/run.py run_workload_case<br/>runtime.verify(), cache + provenance check"]
        BACK["mse_interface/backend.py MSEBackend<br/>hpreece (default) | hammers<br/>→ Snapshot (snapshot.py)"]
        LOOP["evolution/runner.py run_case<br/>log-spaced checkpoints: backend.evolve(t)"]
        BATCH --> RUN --> BACK --> LOOP
    end
    MAN --> BATCH

    %% ---------------- per-checkpoint checker ----------------
    subgraph CC["5 · Checkpoint checker  (evolution/conditions.py, in order)"]
        C1["check_error → ERROR / WALL_TIME"]
        C2["check_merger → BHNS_DISRUPTION / BHNS_PLUNGE<br/>(physics/tidal, kerr) · OTHER_MERGER · EARLY_MERGER"]
        C3["check_unbound → DISRUPTED"]
        C4["check_compact_pair → WRONG_REMNANTS"]
        SP["_assign_spins: χ_BH on BH formation"]
        C5["check_bhns_eccentricity<br/>e_in &gt; threshold → BHNS_ECCENTRIC<br/>(opt-in)"]
        C6["check_zlk_viability (once, at compact BH-NS triple)<br/>i_mut / ε_oct, t_ZLK, t_1PN → ZLK_INACTIVE<br/>(physics/timescales)"]
        C7["wall clock → WALL_TIME"]
        C1 --> C2 --> C3 --> C4 --> SP --> C5 --> C6 --> C7
    end
    LOOP --> C1
    C7 -->|"no outcome → next checkpoint"| LOOP
    LOOP -->|"end_time reached"| SURV["SURVIVED"]

    OUT[("evolution/outcomes.py Outcome<br/>bhns_scatter_data/results/&lt;name&gt;/case_NNNNNN.json<br/>case + result + sampling + run_settings")]
    C1 & C2 & C3 & C4 & C5 & C6 & C7 -->|stop| OUT
    SURV --> OUT

    %% ---------------- analysis ----------------
    subgraph AN["6 · Analysis & outputs  (analysis/, notebooks/)"]
        RATES["analysis/rates.py summarize_workload<br/>yield: conditional or importance-weighted;<br/>ERROR/WALL_TIME = unresolved"]
        SAMP["analysis/samples.py collect_samples<br/>RunSource × N runs, provenance-validated"]
        NB["notebooks/moemults_exploration.ipynb<br/>outcome tables, P–e scatter → bhns_scatter_data/results/exploration/*.png"]
        SAMP --> NB
    end
    OUT --> RATES
    OUT --> SAMP
    BATCH -.->|"final summary"| RATES
```