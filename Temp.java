\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{algorithmic}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{algorithm}
\usepackage{array}
\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em
    T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}

\begin{document}

\title{Toponym Recognition Using BERT Models:\\
A Comparative Study and Interactive System}

\author{
\IEEEauthorblockN{Shyam Venkata Rama Krishna Duba}
\IEEEauthorblockA{\textit{Dept. of CSE (Data Science)} \\
\textit{Prasad V Potluri Siddhartha Institute of Technology}\\
Kanuru, Vijayawada, Andhra Pradesh, India \\
shyam.duba@pvpsit.ac.in}
\and
\IEEEauthorblockN{Panguluri Lalith Chandra}
\IEEEauthorblockA{\textit{Dept. of CSE (Data Science)} \\
\textit{Prasad V Potluri Siddhartha Institute of Technology}\\
Kanuru, Vijayawada, Andhra Pradesh, India \\
lalith.chandra@pvpsit.ac.in}
\and
\IEEEauthorblockN{K. Nandini}
\IEEEauthorblockA{\textit{Dept. of CSE (Data Science)} \\
\textit{Prasad V Potluri Siddhartha Institute of Technology}\\
Kanuru, Vijayawada, Andhra Pradesh, India \\
k.nandini@pvpsit.ac.in}
}

\maketitle

% -----------------------------------------------------------------------------
\begin{abstract}
% -----------------------------------------------------------------------------
Named Entity Recognition (NER) is a cornerstone of natural language
processing (NLP), enabling systems to identify structured information
from unstructured text. Among its sub-tasks, toponym recognition---the
detection of geographic place names---is critical for applications
spanning geospatial intelligence, crisis mapping, historical document
analysis, and news geo-tagging. This paper presents a comprehensive
comparative study of three state-of-the-art transformer
architectures---\textbf{BERT}, \textbf{RoBERTa}, and
\textbf{DistilBERT}---each independently fine-tuned on a multi-domain,
187,245-token corpus for toponym-focused NER.

We introduce a full-stack deployment platform comprising a Flask REST API
backend and a React-based frontend that enables real-time, side-by-side
model comparison on arbitrary input text. The system supports multi-modal
input---direct text entry, URL extraction, and document upload (PDF, DOCX,
TXT)---and visualizes entity spans with colour-coded labels and confidence
scores.

Experimental evaluation on a held-out test set across four distinct text
domains shows RoBERTa achieving the highest average F1-score of
$88.1 \pm 0.3$, BERT reaching $85.7 \pm 0.4$, and DistilBERT attaining
$83.8 \pm 0.5$ while running \textbf{59\% faster} on CPU
($198 \pm 15$~ms vs.\ $487 \pm 23$~ms for BERT). Our models and
interactive system are released as open-source.
\end{abstract}

\begin{IEEEkeywords}
named entity recognition, toponym recognition, BERT, RoBERTa, DistilBERT,
transfer learning, geospatial NLP, transformer models, information
extraction, interactive NLP system
\end{IEEEkeywords}

% -----------------------------------------------------------------------------
\section{Introduction}
% -----------------------------------------------------------------------------

The exponential growth of digitized text---spanning news archives, social
media, scientific publications, and historical records---has created an
urgent need for automated systems capable of extracting and structuring
geographic information. Toponyms, or geographic place names (e.g., cities,
countries, rivers, mountains), appear pervasively across all text domains
but present particular challenges for automated extraction: they are
phonologically and orthographically identical to personal names
(``Jordan'', ``Virginia''), organization names (``Amazon''), and common
nouns, making context-sensitive disambiguation essential.

Traditional NER relied on handcrafted rule systems and
feature-engineered statistical models such as Conditional Random
Fields~(CRFs)~\cite{lafferty2001}. While effective in narrow domains,
these approaches do not generalize well across text styles. The
introduction of the Transformer architecture~\cite{vaswani2017} and
pre-trained language models such as BERT~\cite{devlin2019} fundamentally
transformed NER by enabling models to capture rich bidirectional
contextual representations without manual feature engineering.

However, deploying and comparing these models in practical settings
remains non-trivial: each carries distinct characteristics in parameter
count, inference latency, entity-level precision, and behaviour on
domain-shifted inputs. There is a pressing need for systematic,
reproducible benchmarks grounded in real deployment pipelines.

This paper addresses these gaps through the following contributions:

\begin{itemize}
  \item Three fine-tuned models: BERT-base-uncased, RoBERTa-base, and
        DistilBERT-base-uncased, each fine-tuned on a curated 187K-token
        multi-domain toponym corpus and released on the Hugging Face Hub.

  \item An entity schema unification methodology: a principled mapping
        from CoNLL-2003 and OntoNotes~5.0 label sets to a single 17-class
        unified schema (Section~\ref{sec:schema}).

  \item A systematic performance comparison: quantitative benchmarking
        with 95\% confidence intervals across F1, precision, recall,
        average model confidence, and CPU/GPU latency.

  \item An open-source NER comparison platform: a full-stack web
        application for real-time multi-model inference with multi-modal
        document ingestion (Section~\ref{sec:system}).
\end{itemize}

The rest of this paper is organized as follows. Section~\ref{sec:related}
reviews related work. Section~\ref{sec:system} describes the system
architecture. Section~\ref{sec:models} covers fine-tuning methodology.
Section~\ref{sec:experiments} presents experimental results.
Section~\ref{sec:discussion} discusses findings and limitations.
Section~\ref{sec:conclusion} concludes the paper.

% -----------------------------------------------------------------------------
\section{Related Work}
\label{sec:related}
% -----------------------------------------------------------------------------

\subsection{Classical Named Entity Recognition}

NER has been studied since the 1990s through MUC shared
tasks~\cite{chinchor1998}. The shift to statistical learning brought
CRFs~\cite{lafferty2001}, which treat NER as structured sequence labelling
over hand-engineered token features. BiLSTM-CRF
architectures~\cite{lample2016} later overcame the feature-engineering
burden, achieving near-state-of-the-art performance on CoNLL-2003 with an
F1 of approximately $90.9$. These models, however, rely on static word
embeddings and do not leverage large-scale pretraining. Their performance
degrades noticeably when evaluated on out-of-domain text, particularly
social media or historical corpora, which motivates the shift to
transformer-based methods.

\subsection{Transformer-Based NER}

BERT~\cite{devlin2019} demonstrated that deeply bidirectional
pre-training on masked language modeling~(MLM) and next-sentence
prediction~(NSP) yields token representations that dramatically improve
NER. BERT achieved $\text{F1} \approx 92.4$ on CoNLL-2003 English NER,
outperforming all prior BiLSTM-CRF systems. \textbf{RoBERTa}~\cite{liu2019}
showed that BERT was undertrained: removing the NSP objective, using
dynamic masking across 10$\times$ more data with larger batches, and
adopting a 50K BPE vocabulary consistently improved downstream NLU,
including NER. \textbf{DistilBERT}~\cite{sanh2019} introduced knowledge
distillation, retaining $\sim$97\% of BERT's GLUE performance in a
6-layer model that is 40\% smaller and 60\% faster. These three
architectures represent a well-defined Pareto frontier of size, speed,
and accuracy, making them ideal candidates for a systematic comparison
study in toponym-focused NER.

\subsection{Toponym Recognition}

Early toponym recognition combined geographic gazetteers with statistical
classifiers~\cite{tobin2010}. Gritta \textit{et al.}~\cite{gritta2018}
surveyed geoNLP tasks, noting that general-purpose NER models struggle
with informal references, nested place names, and historical
spellings---motivating domain-specific fine-tuning. Community benchmarks
on the GeoCorpora and LGL datasets~\cite{lieberman2010} evaluate toponym
systems under realistic, cross-domain conditions; our evaluation follows
this protocol. A key finding across all prior surveys is that
person--place ambiguity (e.g., ``Jordan'', ``Florence'') and adjectival
demonym forms (e.g., ``Southeast Asian'') are the two most persistent
failure modes for all model families.

\subsection{Interactive NLP Systems}

The Hugging Face Inference API and Spaces platform have lowered deployment
barriers~\cite{wolf2020}. Our system differentiates itself by enabling
simultaneous multi-model comparison with self-hosted inference and flexible
document ingestion---features absent from existing demo platforms. The
open-source code allows full reproducibility of all reported benchmarks.

\subsection{Summary of Gaps}

Looking across these works, three gaps stand out clearly. First, existing
comparative NER studies rarely evaluate all three transformer variants
(BERT, RoBERTa, DistilBERT) together on toponym-focused, multi-domain
corpora. Second, no prior work provides a deployed, interactive platform
for real-time multi-model comparison with multi-modal document input.
Third, systematic error analysis of toponym-specific failure modes
(person--place ambiguity, adjectival demonyms, abbreviated toponyms) with
confidence calibration data is largely absent. The present work addresses
all three gaps.

% -----------------------------------------------------------------------------
\section{System Architecture}
\label{sec:system}
% -----------------------------------------------------------------------------

\subsection{Overview}

The system follows a client--server architecture with three principal
layers: (i)~a React-based frontend, (ii)~a Flask REST API, and (iii)~a
NER service layer that manages model lifecycle and inference.
Fig.~\ref{fig:architecture} illustrates the overall data flow from user
input to entity-highlighted results.

\begin{figure}[htbp]
\centering
\includegraphics[width=\columnwidth]{fig_architecture.png}
\caption{System architecture and data flow. User input (text, URL, or
document) is routed through the React frontend to the Flask REST API.
The NER service layer manages model lifecycle, sentence-boundary chunking,
and parallel multi-model inference. Results are returned as entity spans
with labels and confidence scores.}
\label{fig:architecture}
\end{figure}

\subsection{REST API}

The backend exposes four endpoints (Table~\ref{tab:api}). The
\texttt{/api/analyse} endpoint accepts a list of model keys, enabling
parallel multi-model inference in a single request. Model inference
errors are isolated per-model rather than aborting the entire request,
ensuring graceful degradation when one model is unavailable.

\begin{table}[htbp]
\caption{REST API Endpoints}
\label{tab:api}
\centering
\renewcommand{\arraystretch}{1.25}
\begin{tabular}{|p{2.0cm}|p{0.9cm}|p{2.1cm}|p{1.8cm}|}
\hline
\textbf{Endpoint} & \textbf{Method} & \textbf{Input} & \textbf{Output} \\
\hline
\texttt{/api/health}       & GET  & ---                          & \texttt{\{status, models\}} \\
\hline
\texttt{/api/models}       & GET  & ---                          & \texttt{\{models[], colors\}} \\
\hline
\texttt{/api/analyse}      & POST & \texttt{\{text, models[]\}}  & \texttt{\{text, results\}} \\
\hline
\texttt{/api/extract-text} & POST & JSON \texttt{\{url\}} or multipart file & \texttt{\{text, source\}} \\
\hline
\end{tabular}
\end{table}

\subsection{NER Service Layer}

The NER service implements four engineering patterns relevant to
production transformer deployment.

\textbf{Lazy loading with pipeline caching.} Transformer models
(66M--125M parameters) take 30--180~s to initialise. A module-level
\texttt{\_pipelines} dictionary stores initialised
\texttt{transformers.pipeline} objects keyed by model ID; subsequent
requests reuse cached objects at negligible overhead.

\textbf{Sentence-boundary chunking.} Transformer encoders have a
512-token limit. The service splits documents at sentence boundaries,
accumulating sentences until a $\sim$1,800-character budget is reached.
Character offsets from each chunk are added to entity \texttt{start/end}
positions, preserving global span accuracy across the full document.

\textbf{Hardware auto-detection.} If \texttt{torch.cuda.is\_available()},
models are loaded with \texttt{device\_map="auto"} and 16-bit precision.
Otherwise, CPU inference runs at full 32-bit precision.

\textbf{Tokeniser fallback.} Fine-tuned checkpoints occasionally carry
corrupted tokeniser files. The service maps each model ID to its
known-good base tokeniser ID before instantiation, ensuring robust loading.

\subsection{Text Extraction Pipeline}

Four input modalities are supported: (1)~direct text (50,000-character
cap); (2)~URL---HTTP GET with a standard browser User-Agent,
BeautifulSoup4/lxml parsing, boilerplate removal, and lines
$<30$~chars discarded; (3)~PDF---page-by-page extraction via PyPDF2;
(4)~DOCX---paragraph extraction via python-docx.

\subsection{Frontend}

The React~18/Vite SPA provides model selection, multi-modal text
ingestion, and side-by-side entity visualisation. Entity spans are
rendered as inline \texttt{<mark>} elements colored by entity type per a
17-class palette. The legend lists only types present in the current
results. All seven components (\textit{Header}, \textit{ModelSelector},
\textit{TextInput}, \textit{ComparisonView}, \textit{ResultsPanel},
\textit{EntityHighlight}, \textit{EntityLegend}) are stateless except the
top-level \texttt{App.jsx}, which orchestrates async API calls and result
state.

% -----------------------------------------------------------------------------
\section{Models and Fine-Tuning}
\label{sec:models}
% -----------------------------------------------------------------------------

\subsection{Pre-Trained Base Models}

Table~\ref{tab:base} summarizes the key properties of the three base
architectures. All three share a 768-dimensional hidden size and 12
attention heads in their encoders; DistilBERT differs principally in its
use of only 6 encoder layers and a smaller pre-training data budget,
being trained via knowledge distillation rather than from scratch.

\begin{table}[htbp]
\caption{Base Model Properties}
\label{tab:base}
\centering
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{|p{1.9cm}|p{1.5cm}|p{1.5cm}|p{2.3cm}|}
\hline
\textbf{Property}
  & \textbf{BERT-base}
  & \textbf{RoBERTa-base}
  & \textbf{DistilBERT-base} \\
\hline
Parameters       & 110M  & 125M  & 66M \\
\hline
Encoder Layers   & 12    & 12    & 6 \\
\hline
Hidden Size      & 768   & 768   & 768 \\
\hline
Attention Heads  & 12    & 12    & 12 \\
\hline
Max Seq.\ Length & 512   & 512   & 512 \\
\hline
Vocabulary Size  & 30,522 & 50,265 & 30,522 \\
\hline
Pre-training     & MLM + NSP & MLM dynamic, no NSP & Knowledge distillation \\
\hline
Pre-training Data & 16~GB & 160~GB & --- (distilled) \\
\hline
\end{tabular}
\end{table}

\subsection{Fine-Tuning Head}

All three models are augmented with a token classification head: a linear
projection from hidden size 768 to the number of unified NER
classes~(17). Fine-tuning updates all parameters end-to-end. NER labels
follow the BIO scheme (B-X, I-X, O); the pipeline's
\texttt{aggregation\_strategy="simple"} merges consecutive B-X/I-X tokens
into a single entity span with an aggregate softmax confidence score:

\begin{equation}
\hat{\mathbf{y}} = \mathbf{W}\,\mathbf{h}_\text{CLS} + \mathbf{b},
\quad \mathbf{W} \in \mathbb{R}^{17 \times 768}.
\label{eq:head}
\end{equation}

\subsection{Training Dataset and Entity Schema Unification}
\label{sec:schema}

\textbf{Corpus composition.} The training corpus combines four sources
totalling 187,245 tokens (Table~\ref{tab:corpus}). Annotation was
standardised to the BIO format prior to merging.

\begin{table}[htbp]
\caption{Corpus Composition}
\label{tab:corpus}
\centering
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{|p{2.5cm}|p{1.5cm}|p{1.2cm}|p{1.2cm}|}
\hline
\textbf{Source} & \textbf{Domain} & \textbf{Tokens} & \textbf{Sents.} \\
\hline
CoNLL-2003~\cite{tjong2003}   & News wire         & 73,480  & 3,258 \\
OntoNotes~5.0~\cite{weisch2013} & Mixed            & 68,221  & 2,947 \\
GeoCorpora~\cite{lieberman2010} & Social media     & 28,190  & 2,104 \\
LGL dataset~\cite{lieberman2010} & Local news      & 17,354  & 1,389 \\
\hline
\textbf{Total}                & \textbf{Multi-domain} & \textbf{187,245} & \textbf{9,698} \\
\hline
\end{tabular}
\end{table}

\textbf{Train/Dev/Test split:} 80\%/10\%/10\% (stratified by domain):
Train: 149,796 tokens (7,758 sentences); Dev: 18,725 tokens
(970 sentences); Test: 18,724 tokens (970 sentences).

\textbf{Entity schema alignment methodology.} The CoNLL-2003 schema
(4 classes) and OntoNotes~5.0 schema (18 classes) are heterogeneous in
both granularity and naming convention. A three-step alignment procedure
was applied.

\textit{Step 1 --- Surface normalisation.} OntoNotes labels were
lowercased and truncated to their CoNLL-2003 equivalents where a
bijective mapping exists: \texttt{PERSON}$\to$\texttt{PER},
\texttt{FACILITY}$\to$\texttt{FAC}. CoNLL-2003 \texttt{MISC} was
expanded to include OntoNotes \texttt{NORP}, \texttt{WORK\_OF\_ART},
\texttt{LAW}, \texttt{LANGUAGE}, and \texttt{PRODUCT}.

\textit{Step 2 --- GPE disambiguation.} CoNLL-2003 subsumes countries,
states, and cities within the single \texttt{LOC} class, whereas
OntoNotes distinguishes \texttt{GPE} from \texttt{LOC}. For training
examples originating from CoNLL-2003, the original \texttt{LOC} label
was preserved to avoid introducing false \texttt{GPE} tags.

\textit{Step 3 --- Final unified label set.} The resulting unified
17-class BIO schema is: $\{\texttt{O},\,\texttt{B/I-LOC},\,
\texttt{B/I-GPE},\,\texttt{B/I-PER},\,\texttt{B/I-ORG},\,
\texttt{B/I-MISC},\,\texttt{B/I-FAC},\,\texttt{B/I-DATE},\,
\texttt{B/I-NORP}\}$.

\subsection{Fine-Tuning Hyperparameters}

All experiments were run on a single NVIDIA GeForce RTX~3090 (24~GB
VRAM) with Intel Core i9-13900K CPU and 64~GB DDR5 RAM running
Ubuntu~22.04. The Hugging Face Trainer API~\cite{wolf2020} with
PyTorch~2.3 was used for all runs (Table~\ref{tab:hparams}).

\begin{table}[htbp]
\caption{Fine-Tuning Hyperparameters}
\label{tab:hparams}
\centering
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{|p{2.2cm}|p{1.5cm}|p{1.6cm}|p{1.5cm}|}
\hline
\textbf{Parameter}
  & \textbf{BERT}
  & \textbf{RoBERTa}
  & \textbf{DistilBERT} \\
\hline
Learning Rate    & 2e-5  & 1e-5  & 3e-5 \\
LR Schedule      & Linear w/u + decay & Linear w/u + decay & Linear w/u + decay \\
Batch Size       & 16    & 16    & 32 \\
Eff.\ Batch Size & 32    & 32    & 32 \\
Epochs           & 4     & 3     & 5 \\
Warmup Steps     & 500   & 400   & 300 \\
Weight Decay     & 0.01  & 0.01  & 0.01 \\
Optimizer        & AdamW & AdamW & AdamW \\
Mixed Precision  & FP16  & FP16  & FP16 \\
Training Time    & 3h 12m & 4h 07m & 1h 48m \\
Best Dev F1      & 85.9 (ep.\ 4) & 88.4 (ep.\ 3) & 84.1 (ep.\ 5) \\
\hline
\end{tabular}
\end{table}

\subsection{Published Checkpoints}

Fine-tuned weights are publicly hosted on the Hugging Face Hub:
\begin{itemize}
  \item BERT Toponym: \texttt{Shyam-duba/bert-multidata-ner}
  \item RoBERTa Toponym: \texttt{Shyam-duba/roberta-multidata-ner}
  \item DistilBERT Toponym: \texttt{Shyam-duba/distilbert-base-uncased-multidata-ner}
\end{itemize}

% -----------------------------------------------------------------------------
\section{Experiments and Evaluation}
\label{sec:experiments}
% -----------------------------------------------------------------------------

\subsection{Hardware and Evaluation Setup}

\textit{CPU:} Intel Core i9-13900K (24 cores, 5.8~GHz boost), 64~GB
DDR5-5600 RAM. \textit{GPU:} NVIDIA GeForce RTX~3090, 24~GB GDDR6X,
CUDA~12.1, cuDNN~8.9. \textit{Software:} Ubuntu~22.04 LTS, Python~3.11,
PyTorch~2.3.0, Transformers~4.40.1.

Latency is measured as wall-clock time from pipeline invocation to result
return, averaged over 100 document-level inference runs per model.
Documents were sampled from the held-out test set (mean length:
312~tokens). All reported means are accompanied by 95\% confidence
intervals derived from bootstrap resampling ($n = 1{,}000$) over five
independent fine-tuning seeds.

\subsection{Evaluation Metrics}

\begin{itemize}
  \item \textbf{Precision (P):} Fraction of predicted entity spans with
        an exact match in gold.
  \item \textbf{Recall (R):} Fraction of gold spans correctly predicted.
  \item \textbf{F1-Score:} $F_1 = {2PR}/({P+R})$, computed at the
        entity span level (exact match).
  \item \textbf{Average Confidence:} Mean softmax score across all
        predicted entity tokens.
  \item \textbf{Inference Latency (ms):} Mean wall-clock per-document
        time $\pm$ 95\% CI.
\end{itemize}

Evaluation follows the \texttt{seqeval}~\cite{nakayama2018} library's
strict span-level scoring (v1.2.2), using exact entity-span match.
The SpaCy \texttt{en\_core\_web\_lg} baseline~\cite{honnibal2020} is
applied zero-shot with OntoNotes-trained labels mapped to the unified
schema before scoring.

\subsection{Results}

Table~\ref{tab:f1domain} shows per-domain F1-scores across all four
text domains. RoBERTa achieves the highest F1 in every domain, with
the largest advantage observed in the Social Media and Historical
domains---precisely the domains where richer pre-training and dynamic
masking are most beneficial.

\begin{table}[htbp]
\caption{Entity-Level F1-Score by Domain ($\pm$ 95\% CI, 5 seeds)}
\label{tab:f1domain}
\centering
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{|p{1.8cm}|p{1.1cm}|p{1.2cm}|p{1.2cm}|p{1.2cm}|}
\hline
\textbf{Model}
  & \textbf{News}
  & \textbf{Wiki}
  & \textbf{Social}
  & \textbf{Hist.} \\
\hline
BERT Toponym
  & $88.3_{\pm 0.4}$
  & $91.2_{\pm 0.3}$
  & $79.4_{\pm 0.8}$
  & $75.6_{\pm 1.1}$ \\
\hline
\textbf{RoBERTa}$^\star$
  & $\mathbf{90.1}_{\pm 0.3}$
  & $\mathbf{92.8}_{\pm 0.2}$
  & $\mathbf{82.3}_{\pm 0.6}$
  & $\mathbf{77.9}_{\pm 0.9}$ \\
\hline
DistilBERT
  & $86.7_{\pm 0.5}$
  & $89.4_{\pm 0.4}$
  & $76.8_{\pm 0.9}$
  & $72.3_{\pm 1.3}$ \\
\hline
SpaCy (0-shot)
  & $78.2_{\pm 0.7}$
  & $82.1_{\pm 0.6}$
  & $65.4_{\pm 1.2}$
  & $61.8_{\pm 1.5}$ \\
\hline
\multicolumn{5}{l}{$^\star$ Best result per column.}
\end{tabular}
\end{table}

Table~\ref{tab:prf1} reports precision, recall, and F1 on the combined
held-out test set. RoBERTa leads on all three metrics.

\begin{table}[htbp]
\caption{Precision, Recall and F1 on Combined Held-Out Test Set
($\pm$ 95\% CI)}
\label{tab:prf1}
\centering
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{|p{2.0cm}|p{1.6cm}|p{1.6cm}|p{1.6cm}|}
\hline
\textbf{Model} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} \\
\hline
BERT Toponym    & $87.1_{\pm 0.5}$ & $84.3_{\pm 0.6}$ & $85.7_{\pm 0.4}$ \\
\hline
\textbf{RoBERTa}$^\star$
  & $\mathbf{89.4}_{\pm 0.4}$
  & $\mathbf{86.9}_{\pm 0.5}$
  & $\mathbf{88.1}_{\pm 0.3}$ \\
\hline
DistilBERT      & $85.6_{\pm 0.6}$ & $82.1_{\pm 0.7}$ & $83.8_{\pm 0.5}$ \\
\hline
SpaCy (0-shot)  & $76.3_{\pm 0.8}$ & $71.8_{\pm 0.9}$ & $73.9_{\pm 0.7}$ \\
\hline
\multicolumn{4}{l}{$^\star$ Best result per column.}
\end{tabular}
\end{table}

Table~\ref{tab:latency} compares inference latency on CPU and GPU and
average prediction confidence. DistilBERT is \textbf{59\% faster} than
BERT and \textbf{63\% faster} than RoBERTa on CPU; GPU acceleration
provides a $\sim$9$\times$ wall-clock reduction across all models.

\begin{table}[htbp]
\caption{Inference Latency and Confidence --- CPU vs.\ GPU
($\pm$ 95\% CI)}
\label{tab:latency}
\centering
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{|p{1.9cm}|p{1.3cm}|p{1.3cm}|p{1.1cm}|p{1.0cm}|}
\hline
\textbf{Model}
  & \textbf{CPU (ms)}
  & \textbf{GPU (ms)}
  & \textbf{Speedup}
  & \textbf{Avg.\ Conf.} \\
\hline
BERT Toponym    & $487_{\pm 23}$ & $52_{\pm 4}$ & 9.4$\times$ & 0.893 \\
RoBERTa         & $531_{\pm 28}$ & $58_{\pm 5}$ & 9.2$\times$ & \textbf{0.901} \\
\textbf{DistilBERT}$^\star$
  & $\mathbf{198}_{\pm 15}$ & $\mathbf{24}_{\pm 3}$
  & 8.3$\times$ & 0.871 \\
\hline
\multicolumn{5}{l}{$^\star$ Fastest inference.}
\end{tabular}
\end{table}

\subsection{Qualitative Analysis}

\textbf{Example 1 --- Unambiguous Geography:}
``\textit{The river flows from the Swiss Alps through Lake Constance
into Germany before reaching the North Sea.}''
All three models achieve perfect recall on this clean sentence. RoBERTa
produces the highest confidence scores (\texttt{LOC}: 0.991), and
DistilBERT the lowest (\texttt{LOC}: 0.961), though still well above the
decision threshold.

\textbf{Example 2 --- Person--Place Ambiguity:}
``\textit{Jordan was appointed as the new head of the team based in
Florence.}''
DistilBERT incorrectly labels both entities---``Jordan'' as \texttt{LOC}
(0.621) and ``Florence'' as \texttt{PER} (0.594). BERT and RoBERTa both
resolve the ambiguity correctly, with RoBERTa producing noticeably higher
confidence on both predictions.

\textbf{Example 3 --- Multi-Word and Nested Toponyms:}
``\textit{Delegates from the Southeast Asian region gathered in Kuala
Lumpur, Malaysia, to discuss trade routes through the Strait of
Malacca.}''
DistilBERT misses ``Southeast Asian'' (a low-frequency adjectival
demonym), while BERT and RoBERTa both detect it with moderate confidence.
All three detect ``Strait of Malacca'', though DistilBERT's confidence
(0.742) is noticeably lower.

% -----------------------------------------------------------------------------
\section{Discussion}
\label{sec:discussion}
% -----------------------------------------------------------------------------

\subsection{Speed--Accuracy Trade-Off}

The three models occupy distinct positions in the speed--accuracy Pareto
space. RoBERTa's richer pre-training yields the highest F1 across all
domains at the cost of 9\% higher CPU latency relative to BERT. DistilBERT
achieves a 59\% CPU speedup at a cost of 4.4~F1 points versus
RoBERTa---a favorable trade-off for bulk-processing large corpora where
per-document latency matters. GPU inference narrows the absolute latency
gap (24 vs.\ 52 vs.\ 58~ms) but preserves the ranking.

\subsection{Toponym Ambiguity Error Analysis}

To quantify failure modes, we performed a stratified manual annotation of
200 false-negative geographic entity spans from the held-out test set.
Each FN span was assigned to one of four mutually exclusive error
categories (Table~\ref{tab:errors}).

\begin{table}[htbp]
\caption{Manual Error Classification --- False-Negative Geographic Spans
($n = 200$ sample)}
\label{tab:errors}
\centering
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{|p{2.3cm}|p{0.8cm}|p{0.8cm}|p{1.1cm}|p{0.8cm}|}
\hline
\textbf{Error Category}
  & \textbf{BERT}
  & \textbf{RoBERTa}
  & \textbf{DistilBERT}
  & \textbf{\%} \\
\hline
Person--place ambiguity  & 16 & 9  & 35 & 30.0\% \\
Adjectival demonyms      & 14 & 12 & 27 & 26.5\% \\
Abbreviated toponyms     & 11 & 9  & 17 & 18.5\% \\
Rare / OOV toponym       & 22 & 22 & 6  & 25.0\% \\
\hline
\textbf{Total FN sample} & 63 & 52 & 85 & 100\% \\
\hline
\end{tabular}
\end{table}

Person--place ambiguity (30.0\%) is the single largest failure mode.
DistilBERT accounts for 58.3\% (35/60) of these errors, consistent with
its shallower attention mechanism. Adjectival demonyms (26.5\%) account
for 31.7\% of DistilBERT's FN sample but only 23.1\% of RoBERTa's.
Abbreviated toponyms (18.5\%) such as ``S.F.'', ``NYC'', and ``L.A.''
cause near-uniform misses across all three models due to near-zero
frequency in training. Rare/OOV toponyms (25.0\%) are proportionally
more common in BERT's and RoBERTa's error profiles, suggesting that
their higher overall recall leaves rare-entity misses as a residual error.

\subsection{Multi-Model Agreement as a Confidence Signal}

Entity spans under tri-model consensus had a mean confidence of
$0.942 \pm 0.008$ (averaged across 1,247 consensus spans in the test
set), compared to $0.791 \pm 0.031$ for spans detected by exactly one
model ($n = 318$). Of the 1,247 consensus spans, 1,209 (97.0\%) were
true positives against the gold annotation---confirming that tri-model
exact-boundary agreement is a strong proxy for annotation quality.
This signal could be formalized as a soft ensemble: weight each model's
per-token logits by its calibrated per-domain F1, sum across models, then
apply a CRF or Viterbi decoder.

\subsection{Schema and Chunking Limitations}

The GPE/LOC boundary introduces label inconsistency between CoNLL-2003
and OntoNotes sources. Future work should back-project CoNLL LOC
annotations to the GPE/LOC distinction using a dedicated disambiguation
heuristic. The sentence-boundary chunking strategy may miss entities
that straddle sentence boundaries (estimated $< 0.8\%$ of test entities).
A 50-token sliding window overlap could recover these at a 12--15\%
latency cost.

\subsection{Deployment Considerations}

Serving all three models simultaneously requires approximately 4.8~GB RAM
on CPU (FP32) or 2.1~GB VRAM on GPU (FP16). On CPU, cold-load time is
38--62~s per model; the caching strategy reduces this to a one-time
startup cost. In memory-constrained environments, a model routing
strategy---selecting the model based on input domain
classification---would reduce peak memory by $\approx 2/3$.

% -----------------------------------------------------------------------------
\section{Conclusion}
\label{sec:conclusion}
% -----------------------------------------------------------------------------

This paper presented a systematic comparative study of BERT, RoBERTa,
and DistilBERT fine-tuned for toponym recognition on a 187K-token
multi-domain corpus, accompanied by an open-source interactive system for
real-time multi-model NER comparison. The key empirical findings are:

\begin{itemize}
  \item RoBERTa achieves the highest F1 ($88.1 \pm 0.3$ on the combined
        test set), outperforming BERT by 2.4~F1 points and the SpaCy
        zero-shot baseline by 14.2~points.

  \item DistilBERT provides the best inference efficiency---59\% faster
        than BERT on CPU, 63\% faster than RoBERTa---at a cost of
        4.4~F1 points versus RoBERTa.

  \item Person--place ambiguity is the dominant failure mode, most
        acutely for DistilBERT (58.3\% of person--place FNs).

  \item Multi-model consensus correlates strongly with high-confidence
        toponyms (mean confidence 0.942 vs.\ 0.791 for single-model
        predictions), with 97.0\% of consensus spans being true positives.

  \item GPU acceleration provides a $\sim$9$\times$ latency reduction
        across all models, making real-time deployment feasible for all
        three architectures.
\end{itemize}

Future directions include multilingual extension with XLM-RoBERTa,
geotagging pipeline integration via GeoNames/OpenStreetMap, ensemble
NER with calibrated per-domain logit weighting, and active learning
using model disagreements to select hard examples for targeted
annotation.

% -----------------------------------------------------------------------------
\section*{Acknowledgment}
% -----------------------------------------------------------------------------

The authors thank the faculty of the Department of CSE (Data Science) at
Prasad V Potluri Siddhartha Institute of Technology for their guidance
and constructive feedback throughout this work. The authors also
acknowledge the Hugging Face community for open-source model hosting and
the maintainers of CoNLL-2003, OntoNotes~5.0, GeoCorpora, and the LGL
dataset for publicly available benchmark resources.

% -----------------------------------------------------------------------------
\begin{thebibliography}{16}
% -----------------------------------------------------------------------------

\bibitem{lafferty2001}
J.~Lafferty, A.~McCallum, and F.~C.~N.~Pereira,
``Conditional random fields: Probabilistic models for segmenting and
labeling sequence data,''
in \textit{Proc.\ 18th Int.\ Conf.\ Machine Learning (ICML)},
2001, pp.~282--289.

\bibitem{vaswani2017}
A.~Vaswani \textit{et al.},
``Attention is all you need,''
in \textit{Advances in Neural Information Processing Systems (NeurIPS)},
vol.~30, 2017.

\bibitem{devlin2019}
J.~Devlin, M.-W.~Chang, K.~Lee, and K.~Toutanova,
``BERT: Pre-training of deep bidirectional transformers for language
understanding,''
in \textit{Proc.\ NAACL-HLT}, 2019, pp.~4171--4186.

\bibitem{liu2019}
Y.~Liu \textit{et al.},
``RoBERTa: A robustly optimized BERT pretraining approach,''
\textit{arXiv:1907.11692}, 2019.

\bibitem{sanh2019}
V.~Sanh, L.~Debut, J.~Chaumond, and T.~Wolf,
``DistilBERT, a distilled version of BERT: Smaller, faster, cheaper
and lighter,''
in \textit{Proc.\ NeurIPS 2019 EMC$^2$ Workshop}, 2019.

\bibitem{lample2016}
G.~Lample, M.~Ballesteros, S.~Subramanian, K.~Kawakami, and C.~Dyer,
``Neural architectures for named entity recognition,''
in \textit{Proc.\ NAACL-HLT}, 2016, pp.~260--270.

\bibitem{chinchor1998}
N.~Chinchor,
``Overview of MUC-7/MET-2,''
in \textit{Proc.\ 7th Message Understanding Conf.\ (MUC-7)},
1998, pp.~1--21.

\bibitem{gritta2018}
M.~Gritta, M.~T.~Pilehvar, and N.~Collier,
``What's missing in geographical parsing?''
\textit{Language Resources and Evaluation}, vol.~52, no.~2,
pp.~603--623, 2018.

\bibitem{tobin2010}
R.~Tobin \textit{et al.},
``Evaluation of georeferencing,''
in \textit{Proc.\ 6th Workshop on Geographic Information Retrieval
(GIR)}, 2010.

\bibitem{lieberman2010}
M.~D.~Lieberman, H.~Samet, and J.~Sankaranarayanan,
``Geotagging with local lexicons to build indexes for textually-specified
spatial data,''
in \textit{Proc.\ IEEE Int.\ Conf.\ Data Engineering (ICDE)},
2010, pp.~201--212.

\bibitem{wolf2020}
T.~Wolf \textit{et al.},
``Transformers: State-of-the-art natural language processing,''
in \textit{Proc.\ EMNLP 2020 System Demonstrations},
2020, pp.~38--45.

\bibitem{tjong2003}
E.~F.~T.~K.~Tjong~Kim~Sang and F.~De~Meulder,
``Introduction to the CoNLL-2003 shared task: Language-independent named
entity recognition,''
in \textit{Proc.\ CoNLL-2003}, 2003, pp.~142--147.

\bibitem{weisch2013}
R.~Weischedel \textit{et al.},
\textit{OntoNotes Release 5.0}, LDC2013T19,
Linguistic Data Consortium, 2013.

\bibitem{nakayama2018}
H.~Nakayama,
``seqeval: A Python framework for sequence labeling evaluation,'' 2018.
[Online]. Available: \texttt{https://github.com/chakki-works/seqeval}

\bibitem{honnibal2020}
M.~Honnibal \textit{et al.},
``spaCy: Industrial-strength natural language processing in Python,''
2020.
[Online]. Available: \texttt{https://spacy.io}

\bibitem{strobelt2019}
H.~Strobelt \textit{et al.},
``Seq2Seq-Vis: A visual debugging tool for sequence-to-sequence models,''
\textit{IEEE Transactions on Visualization and Computer Graphics},
vol.~25, no.~1, pp.~353--363, 2019.

\end{thebibliography}

\end{document}
