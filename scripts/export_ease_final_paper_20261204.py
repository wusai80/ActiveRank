"""Export finalized measurements to v16; retain v13 problem and figure artwork."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'paper/sigir'
O=ROOT/'outputs/ease-final-results-20261204'
S=json.loads((O/'summary.json').read_text())


def write(name,text):
    (P/name).write_text(text.strip()+'\n')


def table(name,caption,label,headers,rows,align,wide=False):
    env='table*' if wide else 'table'
    text='\n'.join([r'\begin{'+env+'}[t]',r'\centering\small',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{@{}'+align+r'@{}}',r'\toprule',
                    ' & '.join(headers)+r' \\',r'\midrule']+[' & '.join(map(str,row))+r' \\' for row in rows]+[r'\bottomrule',r'\end{tabular}',r'\end{'+env+'}'])
    write('generated/'+name,text)


def main():
    backup=P/'versions/pre-v16-20261204/source.zip'
    if not backup.exists():
        backup.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(backup,'w',zipfile.ZIP_DEFLATED) as z:
            for folder in ['sections','generated','figures']:
                for f in (P/folder).rglob('*'):
                    if f.is_file():z.write(f,str(f.relative_to(P)))
            for name in ['main.tex','README.txt']:z.write(P/name,name)
    for name in ['matched-horizon','budget-replay-final','records-per-token-final']:
        for ext in ['pdf','png']:shutil.copy2(O/f'{name}.{ext}',P/f'figures/{name}.{ext}')
    shutil.copy2(O/'summary.json',P/'generated/final-results-20261204.json')
    shutil.copy2(O/'verification.json',P/'generated/final-verification-20261204.json')
    general_path=ROOT/'outputs/ease-general-results-20261204/summary.json'
    general=json.loads(general_path.read_text())
    shutil.copy2(general_path,P/'generated/final-general-results.json')
    rows=[]
    lineup=[
        ('equal_fixed_prefix_h36','Equal fixed quotas','Filtered',36),
        ('calibrated_fixed_h36','Calibrated fixed quotas (13/17)','Filtered',36),
        ('llm_initial_fixed_prefix_h36','Initial-LLM fixed prefixes','Filtered',36),
        ('static_jump_h36','EASE: initial non-prefix','Filtered',36),
        ('gme_filtered_h36','GME Top-30','Filtered',36),
        ('adaptive_filtered_h36',r'Adaptive-$k$ + GME','Filtered',36),
        ('ease_h36','EASE: fixed-quota feedback','Filtered',36),
        ('gme_raw_h36','GME Top-30','Raw',36),
        ('adaptive_raw_h36',r'Adaptive-$k$ + GME','Raw',36),
        ('gme_raw_h800','GME Top-30','Raw',800),
        ('adaptive_raw_h800',r'Adaptive-$k$ + GME','Raw',800),
        ('ease_h800',r'\textbf{EASE: streaming continuation}','Online screening',800)]
    for key,label,pool,h in lineup:
        v=general['methods'][key]
        rows.append([label,pool,h,f"{v['complete']}/400",f"{v['coverage_percent']:.2f}",f"{v['recall_percent']:.2f}",f"{v['mean_records']:.2f}"])
    table('final-general-table.tex',r'Overall results of all approaches on the same 400 questions under $B=30$. Complete coverage and recall use strict document IDs. The pool and per-source access limit $H$ identify each operating setting: filtered H36 controls share current exact-only image screening and LLM-derived needs; raw baselines use neither. The last three rows have matched H800 access. Records denotes mean selected size, not the cap.',
          'tab:results',['Method','Candidate pool','$H$','Complete',r'Cov. (\%)',r'Recall (\%)','Records'],rows,'llrrrrr',wide=True)
    rows=[]
    for h in ('200','400','800'):
        for m,label in [('gme','GME Top-30'),('adaptive_k','Adaptive-$k$'),('ease',r'\method{}')]:
            v=S['horizons'][h][m];rows.append([h,label,f"{v['strict_covered']}/400",f"{v['strict_recall_percent']:.2f}",f"{v['mean_records']:.2f}"])
    table('final-main-table.tex',r'Matched candidate access under $B=30$. Coverage uses strict document IDs. GME ranks the union and selects 30 records in total; Adaptive-$k$ retains its original cutoff and may use fewer slots.','tab:matched-horizons',
          ['$H$','Method','Complete',r'Recall (\%)','Records'],rows,'rlrrr')
    rows=[]
    for h,p in S['paired_ease_vs_gme'].items():
        a=p['table_cluster_bootstrap95_pp'];rows.append([h,f"{p['wins']}/{p['losses']}",f"+{p['delta_pp']:.2f}",f"[{a[0]:.2f}, {a[1]:.2f}]"])
    table('final-paired.tex',r'Paired EASE--GME differences. W/L counts questions covered only by EASE/GME. Intervals resample shared-table clusters.','tab:paired',
          ['$H$','W/L',r'$\Delta$ (pp)',r'95\% interval'],rows,'rrrr')
    h36=S['h36_fixed_quota_controls'];rows=[]
    for m,label in [('equal_fixed_prefix','Equal prefixes'),('llm_initial_fixed_prefix','Initial-LLM prefixes'),('static_jump','Initial non-prefix'),('ease','+ fixed-quota feedback/stop')]:
        v=h36[m];rows.append([label,v['strict_complete'],v['complete'],f"{v['mean_selected']:.2f}"])
    table('final-h36-controls.tex',r'Within-H36 controls with exact-only image deduplication. Exact adds observed exact-payload aliases. This is distinct from the streaming comparison.','tab:h36-controls',
          ['Policy','Strict','Exact','Records'],rows,'lrrr')
    rows=[]
    for name,label in [('baseline_h36','H36 feedback'),('positive_feedback_h36','H36, defer as neutral'),('screen_only','Sequential screening'),('cue_defer','Cue deferral, H200')]:
        v=S['streaming_diagnostics'][name];rows.append([label,v['strict_covered'],f"{v['mean_paid']:.2f}"])
    for h in ('400','800'):rows.append([f'Cue deferral, H{h}',S['horizons'][h]['ease']['strict_covered'],'25.16'])
    table('final-ablation.tex',r'Continuation diagnostics with fixed checkpoint, source counts, and stops. Sequential screening has guard 200 but fills its quotas before rank 36.','tab:ablation',
          ['Continuation','Strict / 400','Records'],rows,'lrr')
    table('final-availability.tex',r'Raw candidate availability, measured after selection using support labels. Missing-within counts available questions not completely covered by EASE.','tab:availability',
          ['$H$','Available','Outside','Missing within'],[[h,a['raw_complete_available'],a['outside_horizon'],a['available_but_not_selected']] for h,a in S['availability'].items()],'rrrr')
    rows=[]
    for m,label in [('equal_fixed_prefix','Equal prefix'),('llm_initial_fixed_prefix','Initial-LLM prefix'),('gme_raw_top30','GME Top-30'),('ease',r'\method{}')]:
        v=S['fresh30_h36_answer_pilot']['summary']['methods'][m];t=v['logical_total_usage'];rows.append([label,f"{v['list_em']:.2f}",v['strict_id_covered'],f"{v['mean_selected']:.2f}",f"{(t['input_tokens']+t['output_tokens'])/1e6:.3f}"])
    table('final-reader30.tex',r'Separate 30-question answer pilot for the H36 fixed-quota policy, not H800 streaming. EM is official list exact match; tokens include planning, feedback, and reader, in millions.','tab:reader30',
          ['Method',r'EM (\%)','Strict','Records','Tokens'],rows,'lrrrr')
    write('sections/experiments.tex',EXPERIMENTS)
    write('sections/abstract.tex',ABSTRACT)
    write('sections/discussion.tex',DISCUSSION)
    # Keep the user's v13 development of the problem and Figure 1 artwork.
    with zipfile.ZipFile(backup) as z:
        intro=z.read('sections/introduction.tex').decode()
        method=z.read('sections/method.tex').decode()
        app=z.read('sections/appendix.tex').decode()
    start=intro.index('We evaluate \\method{} on 400');end=intro.index('Our contributions are as follows:',start)
    intro=intro[:start]+INTRO_RESULTS+'\n\n'+intro[end:]
    intro=intro.replace('updates unresolved requirements, revises remaining source quotas and candidate priorities, and can stop',
                        'updates unresolved requirements and candidate priorities, optionally revises remaining source quotas, and can stop')
    write('sections/introduction.tex',intro)
    method=method.replace('Algorithm~\\ref{alg:ease} gives the actual execution order, which interleaves these conceptual components.',
                          'Algorithm~\\ref{alg:ease} gives the general execution order. Source-quota revision is optional; the evaluated streaming configuration below retains the initial quotas.')
    method=method.replace('checkpoint feedback revises remaining quotas and candidate priorities. Non-prefix',
                          'checkpoint feedback updates candidate priorities and may revise remaining quotas. The evaluated streaming variant holds quotas fixed. Non-prefix')
    marker=r'\subsection{Streaming Continuation in the Evaluated Configuration}'
    if marker in method:method=method[:method.index(marker)]
    write('sections/method.tex',method+'\n'+STREAM_METHOD)
    start=app.index('This appendix specifies');end=app.index(r'\subsection{Cue Definitions',start)
    app=app[:start]+APP_SCOPE+'\n\n'+app[end:]
    if r'\raggedbottom' not in app: app=app.replace(r'\appendix', r'\appendix'+'\n'+r'\raggedbottom')
    # Retain original cue, reserve and allocation equations; scope historical details.
    app=app.replace(r'\paragraph{Selection proxy.}',r'\paragraph{Initial-plan and historical H36 selection proxy.}')
    app=app.replace(r'\paragraph{Screening.}',r'\paragraph{Historical pool screening.}')
    app=app.replace('Images use canonical-PNG hashes for exact aliases, followed by cosine similarity of at least $0.85$ to an earlier retained image using official CLIP ViT-B/32 embeddings.',
                    'Images use canonical-PNG hashes for exact aliases. The earlier development version additionally removed images at CLIP similarity $0.85$; this approximate image filter is disabled in all current exact-only and streaming results.')
    app=app.replace(r'\paragraph{Feedback validation.}',r'\paragraph{Historical quota-revising feedback contract.}')
    app=app.replace('The completed 400-question evaluation contains six initial failures and one feedback-contract failure, retained in Section~\\ref{sec:protocol}.',
                    'The archived quota-revising evaluation contained six initial failures and one feedback-contract failure. The current fixed-quota rerun retains the six initial failures but has no feedback-contract failures (Section~\\ref{sec:protocol}).')
    app=app.replace('the expanded shared-corpus runs have six initial failures and one feedback-contract failure, retained in Section~\\ref{sec:protocol}.',
                    'the historical expanded runs had six initial failures and one feedback-contract failure. The current fixed-quota rerun retains the six initial failures and has no feedback-contract failures (Section~\\ref{sec:protocol}).')
    marker=r'\subsection{Current Fixed-Quota Contract and Streaming Execution}'
    if marker in app:app=app[:app.index(marker)]
    write('sections/appendix.tex',app+'\n'+APP_CURRENT)
    write('README.txt',README)
    # Preserve the full original component study as an explicitly historical artifact.
    archive=P/'reproducibility/historical-v15-experiments.tex'
    with zipfile.ZipFile(backup) as z:archive.write_bytes(z.read('sections/experiments.tex'))
    shutil.copy2(ROOT/'prompts/aggregate-fixed-quota-v1.txt',P/'reproducibility/aggregate-fixed-quota-v1.txt')
    write('generated/result-provenance.json',json.dumps(dict(version=16,results=str(O.relative_to(ROOT)),
          primary='strict annotated support coverage',new_generation_calls=0,
          general_results='outputs/ease-general-results-20261204/summary.json',
          preserved_problem_sha256=hashlib.sha256((P/'sections/problem.tex').read_bytes()).hexdigest(),
          preserved_figure1_sha256=hashlib.sha256((P/'figures/Figure_1_EASE_revised.pdf').read_bytes()).hexdigest(),
          old_experiments='reproducibility/historical-v15-experiments.tex',
          caveat='400 development-exposed questions; fresh30 reader results are H36 only.'),indent=2))


ABSTRACT=r'''
\begin{abstract}
Retrieval-augmented generation typically constructs context from query--candidate relevance scores, although relevant records can repeat acquired information while missing complementary evidence. We argue that the LLM, as the consumer of retrieved data, should guide its own context construction. We propose \method{} (Evidence-guided Allocation and Selection), a training-free controller for budget-constrained acquisition across independently ranked sources. The LLM expresses evidence requirements and source preferences from a small observation; a local allocator assigns source quotas, and a non-prefix selector uses inexpensive cues to spend these quotas on promising records. Checkpoint feedback updates candidate priorities and can stop acquisition. A streaming continuation separates metadata scan depth from the number of selected records. On 400 previously inspected MultiModalQA training-split questions, under the same 30-record cap and candidate horizon of 800 per source, \method{} achieves 62.50\% strict complete annotated-evidence coverage, compared with 33.75\% for GME Top-30. It selects 25.16 records on average. Extending the scan horizon from 200 to 800 adds 28 covered questions without changing per-question source counts or issuing new LLM calls. These results support requirement-guided non-prefix acquisition on the tested workload, while leaving end-to-end generation cost and held-out generalization as open questions.
\end{abstract}
'''

INTRO_RESULTS=r'''We evaluate \method{} on 400 MultiModalQA training-split questions \cite{talmor2021mmqa} using frozen text and image rankings. Under a 30-record cap and matched access through rank 800 per source, \method{} covers all annotated support for 62.50\% of questions, compared with 33.75\% for GME Top-30. Its mean selected size is 25.16 records. Extending local scan depth improves coverage while preserving every question's source counts, isolating a benefit of candidate selection from additional budget. The questions were inspected during development, so we report paired statistics as descriptive evidence and separately present a small answer-generation pilot for the earlier H36 configuration. We retain analyses of components, availability, controller usage, and smaller selection caps.'''

EXPERIMENTS=r'''
\section{Experiments}
\label{sec:setup}
We organize the evaluation around five questions: \textbf{RQ1}, does evidence-guided selection improve coverage under the same candidate access and record cap? \textbf{RQ2}, which continuation mechanisms contribute? \textbf{RQ3}, how much failure comes from candidate availability? \textbf{RQ4}, what context and controller costs are incurred? \textbf{RQ5}, how does selected-context quality change at smaller caps? A separate answer-generation pilot connects evidence selection to downstream QA without treating the two metrics as equivalent.

\subsection{Experimental Setup}
\label{sec:configuration}
\paragraph{Questions and ranked sources.}
We use MultiModalQA \cite{talmor2021mmqa}. Text and images are the two budgeted sources; each question's table is shared background. The shared corpus contains 8,819 text records and 4,412 usable images. A zero-byte image archive entry is excluded from all rankings; no question is removed. Text queues use BM25 on the original question, and image queues use CLIP ViT-B/32 \cite{radford2021clip}. These rankings remain frozen.

The principal evaluation contains 400 question-disjoint training-split questions: an original cohort of 100 and an expansion of 300, spanning 321 tables. Both cohorts were sampled by fixed hash ordering after excluding previously used questions, without selecting on support rank. The original 100 were rerun against the expanded shared corpus. However, all 400 were subsequently inspected during method development, including the streaming changes reported here. They are therefore a development-exposed evaluation set, not a held-out confirmation. The earlier 131-question development study remains separate (Section~\ref{sec:development}).

\paragraph{Evaluated policy.}
We set $B=30$, initially observe two records per source, and use an eight-record checkpoint. The initial planner and checkpoint feedback use the service label \texttt{gpt-6-astra} with high reasoning effort, native images, and fresh contexts without tools, browsing, or memory. Initial prompts retain their historical hints of eight and twelve records; the local allocator rebases the returned semantic state to B30. Initial allocation and checkpoint metadata use a preparation horizon $H_0=36$. The streaming continuation retains these initial source quotas, checkpoint records, and stop decisions, and scans through $H\in\{200,400,800\}$ locally. It does not elicit new horizon-conditioned feedback or infer newly supported facts from unread content.

The same frozen multilingual MiniLM model scores text against the original question and text-relevant requirements. Unprotected text may be skipped below cosine similarity $0.20$. Text near-duplicate removal requires directional trigram overlap at least $0.95$ with critical-token containment. Images use exact canonical-payload deduplication only. Streaming duplicate checks compare against already selected records. Candidates with positive scope, cross-source, or cached priority cues are selected; uncertain candidates are deferred and can be revisited at the scan guard. Section~\ref{sec:streaming} and Appendix~\ref{app:controller} specify the distinction from the earlier pool-wide selector.

\paragraph{Global-ranking baselines.}
GME Top-30 uses the pinned \texttt{GME-\allowbreak{}Qwen2-\allowbreak{}VL-\allowbreak{}2B-\allowbreak{}Instruct} encoder \cite{zhang2025gme}, its official default instruction, and normalized cosine similarity. The query is the original question, without LLM requirements or the shared table appended. Candidates retain original text and native image content. At each $H$, GME scores the raw union of both source prefixes and selects the best 30 records in total, without quotas or EASE filtering. Thus candidate access and the record cap match EASE, while information conditioning and total computation do not. This is a system comparison, not a pure allocation ablation.

Adaptive-$k$ \cite{taguchi2025adaptivek} applies the pinned original largest-gap selector to the same GME score list, with its five-record buffer and 10\% tail exclusion, capped at 30 without filling unused slots. The selection kernel is unchanged; the multimodal GME score space is an explicit adaptation. We retain both raw and filtered H36 versions of GME and Adaptive-$k$. Fixed-quota controls include equal eligible prefixes (15 per source), a calibrated ratio of 13 text and 17 image records selected on the earlier development batch, and initial-LLM quota prefixes. The calibrated control transfers only slots that a source cannot fill. Initial non-prefix selection is an additional EASE variant. All filtered controls share the current exact-only screening and LLM-derived needs and are not independent zero-generation pipelines. Their scores are recomputed from cached rankings without new inference.

\paragraph{Execution checks.}
\label{sec:protocol}
All 400 questions remain in the denominator. Six initial semantic failures retain their unfiltered fallback; eleven initial sufficient-state plans omit feedback. The new fixed-quota prompt yields 383 valid feedback responses, including 73 stops, with no contract failures. Three interrupted network attempts have unknown server usage. Deeper continuation changes selection on the 310 continuing questions; the other 90 retain their recorded outcomes.

Selections are sealed before support labels are loaded. The scan replay verifies identical per-question source counts across horizons and causal trace agreement until the smaller guard. The matched GME run exactly reproduces all 28,800 historical H36 scores and all 400 Top-30 sets. No text is truncated under the retained 1,800-token encoder setting; the longest text has 819 tokens. The new budget replay checks 800 exact EASE/GME B30 endpoints and nested smaller-cap selections. Prompts, model labels, hashes, and selection locks are retained locally. The generation service label is not an immutable weight checkpoint; an anonymous public release remains to be prepared.

\subsection{Evaluation Measures}
Let $G_q$ be the official text and image support IDs and $C_q$ the selected records. Our primary complete-coverage and macro-recall metrics are
\begin{align}
 \cov &= N^{-1}\sum_q\mathbf{1}[G_q\subseteq C_q],\\
 \rec &= N^{-1}\sum_q |G_q\cap C_q|/|G_q|.
\end{align}
Primary scores use strict IDs. A secondary comparison credits exact payload equivalents using the same raw-horizon equivalence groups for both methods; near duplicates never receive credit. Coverage does not equal answer accuracy: annotations can omit alternative evidence and readers can misinterpret sufficient evidence.

We report paired wins/losses, exact two-sided McNemar tests, and 95\% percentile intervals from 10,000 paired question and shared-table-cluster bootstrap resamples (seed 20261204). Holm correction covers the three EASE/GME horizon tests only. These statistics do not correct for development exposure or post-evaluation design choices. Published MMQA scores in Table~\ref{tab:published_mmqa} use different questions, models, and answer metrics; we do not claim an official end-to-end benchmark state of the art.

\subsection{RQ1: Overall Evidence Coverage}
\label{sec:results}
\input{generated/final-general-table}
\paragraph{Overall comparison.}
Table~\ref{tab:results} summarizes every evaluated approach before examining individual mechanisms. It retains fixed-quota controls, initial non-prefix selection, filtered and raw global-ranking baselines, and the H36 and streaming EASE configurations. All rows use the same 400-question denominator, B30 cap, and strict-ID metric; the pool and access columns distinguish their information and candidate settings. Within H36, equal quotas, initial-LLM prefixes, and EASE feedback cover 104, 114, and 142 questions, respectively, compared with 131 for raw GME. At H800, EASE covers 250 versus 135 for raw GME. The cross-horizon rows show the overall operating points; the matched-access comparison below isolates whether the advantage persists when global ranking receives the same candidate range.

\paragraph{Matched-access comparison.}
\input{generated/final-paired}
At H800, EASE covers all annotated support for 250/400 questions (62.50\%), compared with 135/400 (33.75\%) for GME Top-30. Macro recall is 78.86\% versus 58.08\%. There are 153 EASE-only successes and 38 GME-only successes, giving a 28.75-point gain. The paired question interval is $[22.50,35.00]$ points and the table-cluster interval is $[22.51,34.81]$; exact McNemar $p=1.49\times10^{-17}$, or $4.46\times10^{-17}$ after the three-test Holm correction. These are strong within-sample differences, not a substitute for held-out validation.

The advantage holds at all three access limits (Figure~\ref{fig:matched-horizon} and Table~\ref{tab:paired}). EASE increases from 222 to 239 to 250 covered questions as H grows from 200 to 400 to 800. GME covers 143, 137, and 135. Increasing the pool therefore does not by itself improve the global Top-30 result: newly admitted candidates can displace useful records under the same cap. EASE's gain persists after giving GME the same raw candidate access. The two cohorts show the same direction at H800: EASE/GME cover 63/37 of the original 100 and 187/98 of the additional 300. These cohorts share the development exposure and are not independent held-out replications.

Uniform exact-alias credit gives EASE/GME 228/143 at H200, 245/138 at H400, and 256/135 at H800. The main conclusion therefore does not depend on unequal alias exposure. Adaptive-$k$ reaches 11.00--11.75\% complete coverage while selecting only 7.52--7.77 records on average. Its lower coverage describes the original cutoff's operating point, not an equal-size comparison with Top-30.

\begin{figure}[t]
 \centering\includegraphics[width=\columnwidth]{figures/matched-horizon.pdf}
 \caption{Strict complete evidence coverage at matched candidate access and B30. EASE retains identical per-query source counts across horizons. Adaptive-$k$ can stop below B30.}
 \Description{Three groups at horizons 200, 400 and 800 compare GME, Adaptive-k and EASE. EASE coverage rises while both score-only baselines remain substantially lower.}
 \label{fig:matched-horizon}
\end{figure}

\subsection{RQ2: Component and Continuation Analysis}
\label{sec:ablation}
\input{generated/final-ablation}
\paragraph{Allocation and non-prefix selection.}
Within the H36 exact-only configuration, equal prefixes cover 104 questions by strict ID, initial-LLM prefixes 114, and initial non-prefix selection 136 (Table~\ref{tab:results}). The last two have identical per-query source counts, averaging 29.135 records. This isolates a selection benefit within the initial quotas. Adding the newly elicited fixed-quota feedback and stopping reaches 142 with 25.16 records on average. That step changes both priorities and stopping and does not isolate either component alone.

\paragraph{Cheap scanning must distinguish unknown from irrelevant.}
Table~\ref{tab:ablation} holds checkpoint contents, per-source counts, and stop decisions fixed. Sequential duplicate/low-match screening covers only 127 questions and fills its quotas before rank 36, despite a scan guard of 200. Positive-cue deferral reaches 222 at H200. An uninformative title is deferred, not declared irrelevant; remaining slots can return to deferred candidates in original order. This change allows deeper cue-matching candidates to receive slots without requiring a generative judgment for every candidate. It also changes the continuation rule, so the comparison does not isolate metadata depth alone.

Holding that streaming rule fixed, H200 to H400 adds 17 complete cases and H400 to H800 adds 11, with no losses in either step. Every question retains exactly the same source counts and total selected size across these runs. The 28-case improvement therefore arises from selecting different records rather than acquiring more. A larger guard may replace candidates that would have been selected during the smaller guard's terminal fallback; no already acquired checkpoint record is removed within a run.

\paragraph{What feedback and quota revision establish.}
Treating explicit defer decisions as neutral in the H36 selector increases strict coverage from 142 to 145, suggesting that pessimistic metadata judgments can suppress useful candidates. Disabling H36 feedback stopping raises coverage to 143 while increasing mean size to 29.135: stopping saves context but can miss evidence. The historical v13 cumulative ablation found no independent complete-coverage benefit from post-checkpoint quota revision (139 to 138 with exact-alias credit under its older screening). We retain that study in the reproducibility archive, rather than present it as an H800 ablation. The final configuration keeps initial quotas fixed. Its gains support evidence-guided allocation combined with non-prefix selection; they do not establish the necessity of changing quotas after new observations. Ordinary routing cues and LLM-derived needs have not yet been isolated in a same-input global-ranking control.

\subsection{RQ3: Candidate Availability}
\label{sec:availability}
\input{generated/final-availability}
At H800, complete official support is present in the raw candidate union for 374/400 questions. Of the 150 questions EASE does not completely cover, 26 lack complete support within that horizon and 124 have all support available but not selected. At H200 the corresponding counts are 89 and 89. Wider access removes many availability failures while leaving substantial selection headroom.

This decomposition is retrospective: support annotations are used only after selection. Available support need not survive filtering or fit the fixed source counts, and the controller cannot identify it with oracle knowledge. The result also explains why more scan depth is useful but insufficient. At every tested guard, 309 queries reach the guard in at least one source. A guard limits local search effort; it is not evidence that the source has no useful tail.

\subsection{RQ4: Context Size and Controller Usage}
\label{sec:tokens}
EASE selects 25.16 records on average versus 30 for GME. Across the 400 questions, this is 10,064 versus 12,000 records, a 16.13\% reduction in selected context size. It is not a token reduction of the same proportion: text lengths and native-image tokenization vary.

\begin{figure}[t]
 \centering\includegraphics[width=\columnwidth]{figures/records-per-token-final.pdf}
 \caption{Selected records per 1,000 attributable controller tokens. Prefix and static-jump controls inherit initial planning; feedback policies also inherit checkpoint usage. Raw GME has no controller-generation tokens and is omitted. Reader and encoder costs are outside this ratio.}
 \Description{Initial-only controls select about 0.9 records per thousand controller tokens; H36 and H800 EASE each select about 0.5.}
 \label{fig:records-tokens}
\end{figure}
We retain the throughput measure requested by the context-construction task:
\begin{equation}
 \mathrm{Records/1k\ tokens}=1000\sum_q|C_q|/\sum_q T_q,
\end{equation}
where $T_q$ counts attributable controller input and output. Initial planning contributes 13,062,181 tokens from 795 logical calls. The 383 fixed-quota feedback calls contribute 6,970,281, for a total of 20,032,462 and 0.502 selected records per 1,000 controller tokens. Initial-only equal prefixes, initial-LLM prefixes, and static jumping yield 0.918, 0.892, and 0.892. Feedback has lower record throughput; this ratio does not measure evidence utility. H36 and H800 share the same tokens and selected counts, while their coverage differs.

H200/400/800 selection and the budget/statistical replay add no generative calls. Reused semantic judgments nevertheless retain their attributable cost. Including the initial metadata exposure, mean candidate metadata counts across both sources rise from 286.26 to 537.98 to 1,026.25, while selected size remains 25.16. Thus wider access increases local processing even when generation and selected context do not increase. The three scan configurations take 31.13 seconds locally with cached features, including 571 additional local text encodings; this is incremental replay time, not end-to-end latency. The matched GME work spans 13,220 unique candidate records and 640,000 question--candidate appearances at H800. Its encoder/scoring phase takes 414.24 seconds with substantial cache reuse. These timings cover different pipeline components and cannot establish a speedup. Cached-input and reasoning-output tokens are subsets of input/output totals; unknown usage from interrupted requests is not assumed zero.

\subsection{RQ5: Selected-Context Budget Sensitivity}
\label{sec:budget}
\begin{figure*}[t]
 \centering\includegraphics[width=.86\textwidth]{figures/budget-replay-final.pdf}
 \caption{Strict complete coverage for selected-context caps B10/B20/B30. EASE uses nested truncations of its cached H800/B30 plan, preserving the checkpoint and stop decisions; initial-LLM prefixes similarly reuse B30 judgments. GME takes Top-B from H800. Prefix controls retain their H36 screened pools and are labeled accordingly. No new budget-conditioned model calls are made.}
 \Description{EASE covers 149, 234 and 250 questions, GME covers 57, 100 and 135, with H36 prefix controls separately labeled.}
 \label{fig:budget}
\end{figure*}
We replay $B\in\{10,20,30\}$ while preserving already acquired evidence. Within-source selection orders remain unchanged. A deterministic proportional merge follows the cached B30 residual quotas, choosing the source furthest below its target share and text on ties. All selections are nested and B30 exactly reproduces the original EASE and GME endpoints. The experiment measures the quality of smaller selected contexts under a frozen policy; it is not a new policy optimized or prompted for each budget.

EASE covers 149, 234, and 250 questions at B10, B20, and B30, respectively (37.25\%, 58.50\%, and 62.50\%). Mean selected sizes are 9.47, 17.37, and 25.16. GME covers 57, 100, and 135 questions (14.25\%, 25.00\%, and 33.75\%) at the same H800 access. The H36 equal and initial-LLM prefix controls cover 48/73/104 and 53/89/114. The B20 to B30 continuation adds 16 complete cases for EASE. Because planning and checkpoint decisions were elicited for the inherited setup, their original tokens remain attributable at all three replay caps.

\subsection{Separate Answer-Generation Pilot}
\input{generated/final-reader30}
We additionally evaluate 30 previously unused training-split questions, selected by a fixed hash from 220 eligible questions after excluding prior IDs and normalized question text. This pilot tests the H36 exact-only fixed-quota policy, before the wider streaming continuation, and must not be interpreted as an H800 answer result. The same model reads native selected content and the shared table, without needs, ranks, priorities, or support labels. Identical contexts reuse the same answer receipt.

EASE answers 17/30 correctly under official list exact match, versus 14/30 for each baseline (Table~\ref{tab:reader30}); list F1 is identical in this sample. Each paired comparison has three wins and no losses, with exact McNemar $p=0.25$. The direction is encouraging but not statistically conclusive. Strict support coverage is 9/30 for EASE and 10/30 for GME, further illustrating that annotated coverage and answer correctness are distinct outcomes. The pilot used 60 initial calls, 29 feedback calls, and 100 distinct reader calls, with 20 context reuses. EASE's reader-only usage is lower, but its total planning-plus-reader usage is 2,030,506 tokens versus 577,835 for GME. We therefore do not claim end-to-end token savings.

\subsection{Earlier Development Results}
\label{sec:development}
The 131-question development batch is retained separately in Table~\ref{tab:development}. Its historical alias-aware coverage is 71/131 for the full controller, 47 for equal quotas, 53 for initial-LLM fixed quotas, and 68 for filtered GME. Its feedback provenance includes 57 actual-feedback cases, 11 deterministic cases, and 63 outcomes established by invariance arguments. These figures informed development, use an earlier policy, and are neither pooled with the 400 questions nor used for current cost estimates.
\input{generated/development_table}
'''

STREAM_METHOD=r'''
\subsection{Streaming Continuation in the Evaluated Configuration}
\label{sec:streaming}
The general framework permits quota revision, but the final evaluated configuration freezes $\mathbf{k}^0$ after initial planning. It prepares the initial plan and checkpoint at $H_0=36$ and obtains candidate priorities and a stop decision from a fixed-quota feedback prompt. This isolates how the allocated slots are spent. The metadata scan guard $H$ can exceed $H_0$ without sending the additional candidates to the LLM.

Starting from the irrevocable checkpoint, each source is scanned sequentially in its original order. Only the current record's local features are requested. Exact duplicates of selected records are skipped; unprotected text also undergoes the stated overlap and low-match checks. A candidate carrying a question/table-scope match, an initially observed cross-source entity cue, or a cached positive feedback priority is selected if its source has an unfilled slot. Otherwise it enters an uncertainty buffer. A lack of positive cues is not treated as proof that its contents are useless. At the guard, buffered candidates are reconsidered in rank order, with screening rechecked against the updated selected set, until the source quota is filled or candidates are exhausted. Explicit LLM defer decisions are neutral in this continuation. Images undergo exact-only duplicate checks, not approximate visual-similarity rejection.

This continuation replaces the pool-wide priority sort of Equation~\eqref{eq:selector}. It neither inspects the future suffix to choose a jump nor assumes that a title proves an unread visual relation. A candidate contributes to the record budget when selected for content acquisition; local metadata and matching computation are measured separately. The selected continuation is evaluated offline, so its contents do not generate further evidence-state updates. Earlier acquired records are never refunded. Increasing $H$ may change the final fallback set in a separate run, while the decisions preceding the smaller guard remain the same. Source-wise feasibility follows by retaining the checkpoint and adding at most $k_s^0-|E_c\cap D_s|$ distinct records.
'''

APP_SCOPE=r'''This appendix retains the v13 cue definitions and initial allocator, and distinguishes the historical pool selector from the current streaming continuation. The general formulation supports $n$ sources; the experiment instantiates text and image queues with a shared table. Source-quota revision and approximate image filtering describe historical variants only. The final configuration uses the fixed-quota contract and selected-reference screening specified below. The source locks reproduce all 400 current selection endpoints; six initial semantic failures retain their recorded fallback.'''

APP_CURRENT=r'''
\subsection{Current Fixed-Quota Contract and Streaming Execution}
The fixed-quota prompt has five keys: \texttt{evidence\_\allowbreak{}summary}, \texttt{requirements}, \texttt{candidate\_\allowbreak{}decisions}, \texttt{stop}, and \texttt{selection\_\allowbreak{}reason}. It forbids source-count revision. Supported or conflicted requirements require citations to supplied checkpoint records or C01; prioritized candidates must reference open or conflicted requirements. Unread metadata cannot serve as observed support. The supplied prompt is retained as \texttt{aggregate-fixed-quota-v1.txt}. All 383 current feedback outputs pass validation. Invalid initial states retain the shared unfiltered fallback; transport failures can be resumed without regenerating valid outputs. Three no-output network attempts are archived with unknown usage.

The streaming state contains selected IDs and their local features, an iterator over the current source, and an ordered buffer of deferred candidates. Exact hashes and text overlap are compared only against selected records, not every earlier scanned candidate. Text retains the frozen $0.20$ low-match and $0.95$ overlap thresholds and its critical-token/protected-cue guards. Initial checkpoint records remain charged even when duplicated. Images use canonical-PNG hashes; approximate CLIP similarity is not a removal rule. Positive cues are native question/table title matches, cross-source title matches frozen from the initial observation, or a cached prioritize decision within H36. No new LLM priorities are invented beyond H36. Metadata titles do not update a requirement to supported.

On reaching $H$, the selector rechecks buffered candidates against the current selected set in original order. This is a terminal fallback, not removal and replacement of already acquired records. Stop decisions and initial quotas remain identical for H200/H400/H800. The matched GME baseline uses original-query cosine scores over each raw union; its pinned model revision and source hashes are recorded in the result manifest. The finalizer loads support labels only after sealing new budget and Adaptive-$k$ selections. Statistical seed, resample count, cohort membership, input hashes, and per-question comparisons are included in the generated results.
'''

DISCUSSION=r'''
\section{Discussion and Conclusion}
We present \method{}, a training-free framework that connects an LLM's evidence requirements to source allocation and non-prefix selection. A bounded local scan separates the number of candidates considered from the number of records acquired. The evaluated configuration preserves question-conditioned initial quotas and uses checkpoint feedback for candidate priorities and stopping; it does not depend on post-checkpoint quota revision.

Under matched H800 access and B30, EASE achieves 62.50\% strict complete evidence coverage versus 33.75\% for original GME Top-30, selecting 25.16 rather than 30 records on average. Expanding the local scan from H200 to H800 adds 28 covered questions with unchanged per-question source counts and no new generative calls. This supports the usefulness of spending a fixed context budget beyond source prefixes. It does not imply that metadata reveals the contents of unseen records or that global relevance ranking always fails.

The evidence remains bounded by one benchmark, two budgeted sources, one service model, and a development-exposed 400-question sample. Shared tables and LLM needs provide information absent from the original GME query, so the system-level gain does not isolate any single component. Local scanning is inexpensive incrementally, but planning and feedback have substantial attributable costs. The separate 30-question H36 reader pilot is not conclusive, and H800 answer accuracy remains unmeasured. Future evaluation should freeze the streaming policy before new questions, test input-matched ranking controls, and measure end-to-end quality and cost on additional workloads.
'''

README='''EASE v16: finalized experimental results, 2026-12-04

This update preserves the v13 problem formulation and Figure 1 PDF artwork.
The method text documents the actual fixed-quota streaming configuration;
historical quota revision remains explicitly optional. Approximate image
deduplication is disabled in the current results.

The original five experiment groups remain: coverage, component analysis,
availability, records per token, and B10/B20/B30 replay. Add matched GME and
original Adaptive-k at H200/H400/H800; include the separate H36 reader pilot.
Strict document-ID coverage is primary. All 400 questions remain included.
The first experiment opens with the complete all-method comparison table,
including calibrated quotas and raw/filtered GME and Adaptive-k; subsequent
analyses refer back to it instead of repeating the same H36 tables.

Reproduce statistics, cached budget selection, and plots:
  /opt/miniconda3/bin/python3.13 scripts/finalize_ease_results_20261204.py
Restore all-method overview from current exact-only pools:
  /opt/miniconda3/bin/python3.13 scripts/restore_ease_general_results_20261204.py
Export manuscript sources:
  /opt/miniconda3/bin/python3.13 scripts/export_ease_final_paper_20261204.py
These commands run from the repository and require the archived experiment
outputs. No new LLM calls or embedding inference are made by this finalizer.

Build in this directory:
  tectonic --keep-logs --keep-intermediates -o build/v16-final-20261204 main.tex
Use a modern TeX distribution; the machine's TeX Live 2016 is too old for acmart 2.22. Select main.tex in Overleaf.
The online Overleaf project has not been synchronized by this update.

generated/final-results-20261204.json contains the measurements and scope.
generated/final-verification-20261204.json records source hashes and checks.
reproducibility/historical-v15-experiments.tex archives the earlier protocol;
it is not an active manuscript input. Old generated tables/figures retained
for provenance must not be treated as current results or regenerated over
the final exports. The older generate_assets.py must not regenerate v16.

The 400 questions have development exposure. Smaller-budget replay is not
fresh budget-conditioned inference. The independent 30-question answer pilot
belongs to H36, not H800. Neither global SOTA nor end-to-end token superiority
is established. This remains a working draft, not a submission-ready claim.
'''

if __name__=='__main__':main()
