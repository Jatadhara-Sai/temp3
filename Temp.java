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

\title{SENTINEL AI: An Explainable AI Agent-Based Framework\\
    for Real-Time Multi-Class Violence Detection\\
    in Surveillance Videos}

\author{
\IEEEauthorblockN{Md. Nayeemuddin}
\IEEEauthorblockA{\textit{Dept. of Computer Science \& Engg.} \\
\textit{[Institution Name]}\\
        Hyderabad, India \\
        22501A4439@institution.edu}
\and
\IEEEauthorblockN{P. Prabhas Reddy}
\IEEEauthorblockA{\textit{Dept. of Computer Science \& Engg.} \\
\textit{[Institution Name]}\\
        Hyderabad, India \\
        22501A4452@institution.edu}
\and
\IEEEauthorblockN{P. Ramya}
\IEEEauthorblockA{\textit{Dept. of Computer Science \& Engg.} \\
\textit{[Institution Name]}\\
        Hyderabad, India \\
        23505A4406@institution.edu}
}

\maketitle

\begin{abstract}
Violence detection in surveillance systems is crucial for improving public
safety and enabling rapid emergency response. However, most existing deep
learning approaches focus only on binary classification of violent versus
non-violent activities, limiting their ability to recognize distinct types
of anomalies and provide interpretable results. These systems often suffer
from false alarms, limited contextual understanding, and poor
generalization. To address these limitations, this paper presents
\textit{SENTINEL AI}, an explainable AI agent-based framework for
real-time multi-class violence detection in surveillance videos. The system
integrates three AI components operating concurrently: YOLOv8n for
human-centric frame filtering and person counting, a fine-tuned
TimesFormer for spatiotemporal action recognition across 14 crime
categories, and LLaMA 3.1~8B (served via Groq API) for generating concise
natural-language security alerts. A multi-threaded Flask backend enables
parallel processing across webcam, CCTV/RTSP, and uploaded video sources
with a source-switching mechanism guaranteeing race-condition-free state
transitions. Experimental results demonstrate 98.8\% test accuracy on
fully unseen footage after a single fine-tuning epoch, a mean inference
latency of 18.5~ms per sequence (54~FPS-equivalent), and near-perfect
per-class recall across all high-priority threat categories. The
natural-language explanation layer directly addresses the trust and
transparency gap prevalent in prior surveillance AI systems.
        \end{abstract}

\begin{IEEEkeywords}
        violence detection, surveillance, multi-class classification, anomaly
        detection, explainable AI, YOLOv8, TimesFormer, spatiotemporal features,
        large language model, real-time processing, multi-threading
\end{IEEEkeywords}

% ─────────────────────────────────────────────────────────────────────────────
        \section{Introduction}
% ─────────────────────────────────────────────────────────────────────────────

The proliferation of surveillance infrastructure in public spaces,
        transportation hubs, and commercial premises has created an urgent demand
for automated, intelligent monitoring systems capable of detecting criminal
or hazardous activities without requiring continuous human attention.
Traditional CCTV deployments rely entirely on human operators to review
live feeds---a model that is both labor-intensive and error-prone,
particularly in large-scale installations managing hundreds of simultaneous
camera streams \cite{duja2024}.

Recent deep learning advances have enabled automated video understanding
that can detect anomalous behavior; however, most deployed systems remain
limited to \textit{binary} violence/non-violence classification~\cite{khan2025}.
Such coarse categorization is insufficient for real operational contexts,
where the appropriate emergency response differs fundamentally between, for
example, a shoplifting incident and an active shooting scenario.
Furthermore, when AI systems flag events without providing
human-readable justification, security operators face a trust gap that
reduces the practical utility of automation \cite{wang2025}.

Several additional challenges persist in the literature. First, many
frameworks are not integrated into deployable full-stack applications, and
their real-time feasibility on live streams remains undemonstrated.
        Second, multi-source input flexibility---switching seamlessly between
webcam, IP cameras, and recorded footage---has not been addressed.
Third, natural-language explainability, proven to improve operator
response quality in other safety-critical domains, has not been applied to
crime-type-aware surveillance AI.

This paper presents \textbf{SENTINEL AI}, a framework that addresses these
limitations through four coordinated contributions:
        \begin{itemize}
  \item A fine-tuned TimesFormer model for 14-class action recognition spanning
        a comprehensive range of criminal and hazardous event types.
        \item Real-time YOLOv8n person detection providing spatial grounding and
person-count context for each prediction cycle.
  \item LLaMA 3.1~8B natural-language alert generation that transforms raw
classification outputs into actionable, two-sentence security alerts,
directly addressing the explainability gap.
  \item A production-grade multi-threaded Flask backend supporting three live
video source types with thread-safe source switching, continuous
WebSocket video streaming, and severity-tiered visual overlays.
\end{itemize}

The remainder of this paper is organized as follows. Section~II reviews
related literature. Section~III describes the system architecture.
        Section~IV details the multi-threaded pipeline. Section~V presents the
methodology. Section~VI reports experimental results. Section~VII discusses
limitations and future directions. Section~VIII concludes.

        % ─────────────────────────────────────────────────────────────────────────────
        \section{Related Work}
% ─────────────────────────────────────────────────────────────────────────────

        \subsection{Deep Learning for Violence and Anomaly Detection}

Khan \textit{et al.}~\cite{khan2025} proposed a three-stage framework for
industrial surveillance: a lightweight MobileNet-SSD CNN for person
detection to filter irrelevant frames, a C3D network for spatiotemporal
feature extraction over 50-frame clips, and a Softmax classifier for
binary violent/non-violent categorization with real-time alerting. While
accuracy improves over prior baselines, cross-dataset experiments show
        degraded generalization, and the binary output limits operational
actionability. The system produces false positives in occluded or crowded
scenes and does not incorporate explainability components.

        Shoaib \textit{et al.}~\cite{shoaib2023} introduced two keyframe selection
strategies---DeepKeyFrm and AreaDiffKey---to reduce redundant computation.
Classification used EvoKeyNet (CNN with evolutionary feature selection) and
KFCRNet (CNN features fused with an ensemble of LSTM, Bi-LSTM, and GRU).
Evaluation across five datasets demonstrated strong accuracy and AUC, but
the approach requires careful threshold tuning and lacks explainable AI
integration. Generalization to complex real-world dynamic environments
remains challenging.

        \subsection{Benchmark Surveys}

Duja \textit{et al.}~\cite{duja2024} conducted a comprehensive review of
deep learning anomaly detection in surveillance video, comparing
reconstruction-based, prediction-based, and hybrid approaches across
standard benchmarks. Persistent challenges identified include poor
cross-dataset generalization, absence of large-scale realistic anomaly
datasets, high computational cost, and lack of a standardized evaluation
protocol. A complementary survey~\cite{survey2023} further highlights
difficulty detecting rare or subtle anomalies and limited real-time
deployment capability.

        \subsection{Explainability in Video AI}

Wang and Liu~\cite{wang2025} proposed STAA (Spatio-Temporal Attention
        Attribution), an XAI method that extracts spatial and temporal importance
directly from Transformer self-attention weights in a single forward pass
        ($\approx$150~ms latency). While STAA provides meaningful visual
explanations for model predictions, it is restricted to Transformer
architectures and may not capture full causal feature importance due to
attention noise. Crucially, STAA produces \textit{visual} explanations
        (heatmaps), whereas operators in security contexts benefit more from
\textit{natural-language} alerts that directly recommend actions.

\subsection{Gap Summary}

Across the surveyed literature, three consistent gaps emerge: (i)~binary
classification limits actionable intelligence; (ii)~natural-language
explainability for non-technical security operators is absent; and
        (iii)~real-time multi-source integration in a single deployable framework
has not been demonstrated. SENTINEL AI addresses all three gaps
simultaneously.

% ─────────────────────────────────────────────────────────────────────────────
        \section{System Architecture}
% ─────────────────────────────────────────────────────────────────────────────

        \subsection{Overview}

SENTINEL AI is a full-stack, multi-threaded surveillance intelligence
platform. The backend is a Python Flask application extended with
WebSocket support via Flask-Sock. Three AI models operate concurrently on
a shared frame buffer, coordinated through Python threading primitives.
Their merged output is served to a browser-based real-time dashboard
over HTTP polling and WebSocket streaming, as shown in
Fig.~\ref{fig:architecture}.

        \begin{figure}[htbp]
        \centering
\includegraphics[width=\columnwidth]{fig_architecture.png}
        \caption{SENTINEL AI system architecture. Video from three source adapters
    feeds a shared prediction buffer. YOLOv8n, TimesFormer, and LLaMA operate
    concurrently as separate threads. Annotated frames are streamed to the
    browser over WebSocket while detection results are polled via HTTP.}
\label{fig:architecture}
\end{figure}

\subsection{Video Input Sources}

Three source adapters populate the shared frame buffer:

        \textbf{Webcam.} OpenCV \texttt{VideoCapture(0)} opens the locally
connected camera. Buffer size is set to~1 to always retrieve the most
recent frame and avoid latency accumulation. The stream runs at
640$\times$480 pixels at up to 30~FPS.

\textbf{CCTV/RTSP.} IP camera connectivity is implemented through an
FFmpeg subprocess rather than OpenCV's native RTSP reader, which is
unreliable with special characters in credentials and non-standard RTSP
stacks. FFmpeg is launched with TCP transport (\texttt{-rtsp\_transport
    tcp}) and instructed to decode and scale frames to 640$\times$480, emitting
raw BGR24 pixels to its stdout pipe. The Python
\texttt{ffmpeg\_capture\_thread} reads exactly $640 \times 480 \times 3 =
        921{,}600$~bytes per frame, converts the byte buffer to a NumPy array, and
reshapes it into an OpenCV-compatible frame matrix. Credentials are masked
with asterisks before any logging operation.

        \textbf{Uploaded Video.} An MP4 (or compatible) file is saved and decoded
by a background thread using \texttt{cv2.VideoCapture}. All frames are
loaded into a \texttt{video\_frames} list for loop playback. For very long
videos ($>$3000 frames), alternate frames are skipped to halve memory
usage while preserving playback speed.

\subsection{Frontend Dashboard}

The browser-based dashboard (Fig.~\ref{fig:dashboard}) is served as a
single \texttt{index.html} file by the Flask application. It displays the
live annotated video stream, current activity label with confidence score,
        person count, severity indicator, LLM-generated alert text, and a
time-stamped event log. Severity is communicated through color-coded visual
overlays: red for DANGER, orange for WARN, and green for NORMAL.

\begin{figure}[htbp]
        \centering
\includegraphics[width=\columnwidth]{fig_dashboard.png}
        \caption{SENTINEL AI browser dashboard showing the live annotated video
    pane (left), real-time detection results panel with confidence meter and
    LLM alert text (right), and the event log timeline (bottom).}
\label{fig:dashboard}
\end{figure}

% ─────────────────────────────────────────────────────────────────────────────
        \section{Multi-Threaded Pipeline}
% ─────────────────────────────────────────────────────────────────────────────

        \subsection{Thread Responsibilities}

The backend runs five concurrent threads coordinated through eight named
\texttt{threading.Lock} objects and a \texttt{threading.Event}
(\texttt{stop\_event}). Table~\ref{tab:threads} summarizes each thread's
role and timing.

\begin{table}[htbp]
        \caption{Concurrent Thread Responsibilities and Timing}
\label{tab:threads}
\centering
\renewcommand{\arraystretch}{1.25}
        \begin{tabular}{|p{2.0cm}|p{1.4cm}|p{4.0cm}|}
        \hline
\textbf{Thread} & \textbf{Interval} & \textbf{Responsibility} \\
        \hline
\texttt{capture\_thread} & Continuous &
Reads webcam frames via OpenCV; writes to \texttt{raw\_frame} and
\texttt{pred\_buf} (capped at 96 frames). \\
        \hline
\texttt{ffmpeg\_capture} & Continuous &
Reads raw BGR bytes from FFmpeg stdout for RTSP sources; reconstructs
NumPy frames. \\
        \hline
\texttt{yolo\_thread} & 250~ms &
Runs YOLOv8n on the latest frame; draws person bounding boxes and
severity-coded activity overlay; writes to \texttt{ann\_frame}. \\
        \hline
\texttt{predict\_thread} & 5~s &
Samples 16 frames from \texttt{pred\_buf}; runs TimesFormer inference;
updates \texttt{latest\_result}; triggers LLM on label change. \\
        \hline
\texttt{video\_ws} & 25~FPS target &
JPEG-encodes and Base64-transmits \texttt{ann\_frame} to the browser over
WebSocket; paces to target FPS. \\
        \hline
\end{tabular}
\end{table}

\subsection{Thread Safety and Source Switching}

Race conditions on shared state (raw frame, annotated frame, prediction
        buffer, capture handle, video index, FFmpeg process, source identifier)
are prevented through dedicated locks. When the user switches sources or
issues a stop command, the \texttt{\_hard\_stop()} procedure is called
inside a master \texttt{switch\_lock}:

        \begin{enumerate}
  \item \texttt{stop\_event.set()} pauses all processing threads.
        \item \texttt{source\_id} is atomically incremented, causing all active
WebSocket sender threads to exit their loops immediately.
        \item The OpenCV capture is released; the FFmpeg subprocess is
        \texttt{SIGKILL}ed and reaped.
  \item All shared frame buffers and the prediction buffer are cleared.
  \item A 100~ms sleep allows WebSocket threads to observe the new
        \texttt{source\_id} before \texttt{stop\_event.clear()} re-arms
processing threads for the incoming source.
\end{enumerate}

All background threads are started with \texttt{daemon=True}, ensuring
they are automatically terminated when the Flask server process exits,
preventing zombie threads on graceful shutdown.

        % ─────────────────────────────────────────────────────────────────────────────
        \section{Methodology}
% ─────────────────────────────────────────────────────────────────────────────

        \subsection{Person Detection: YOLOv8n}

YOLOv8 Nano~\cite{jocher2023} is used for real-time person detection. The
nano variant is selected to balance detection accuracy with inference
speed, maintaining the 250~ms YOLO cycle alongside concurrent TimesFormer
inference. The model uses its pre-trained COCO weights without further
fine-tuning. Inference runs at a reduced input resolution of
$320\times320$ pixels to minimize latency. COCO class~0 (person)
detections are extracted; green bounding boxes and person labels are drawn
on the annotated frame, and the detected count $N_p$ is stored for
inclusion in the LLM prompt. Severity-coded banner overlays are also
composited at this stage:

        \begin{equation}
\text{overlay}(f) =
        \begin{cases}
\text{red banner} & \text{if severity} = \textsc{Danger} \\
        \text{orange banner} & \text{if severity} = \textsc{Warn} \\
        \text{green label} & \text{if severity} = \textsc{Normal}
\end{cases}
\end{equation}

\subsection{Action Recognition: TimesFormer}

TimesFormer (Time-Space Transformer)~\cite{bertasius2021} applies divided
space-time self-attention over a sequence of image patch tokens, enabling
the model to capture both local appearance and long-range temporal
dynamics. We use the base variant pre-trained on Kinetics-400
        (\texttt{facebook/timesformer-base-finetuned-k400}) as backbone, replacing
its original 400-class head with a linear layer:
        \begin{equation}
\hat{\mathbf{y}} = \mathbf{W}\,\mathbf{h}_\text{CLS} + \mathbf{b},
        \quad \mathbf{W} \in \mathbb{R}^{14 \times 768},
        \end{equation}
where $\mathbf{h}_\text{CLS} \in \mathbb{R}^{768}$ is the CLS-token
embedding output by the final Transformer encoder block.

        Fine-tuning is performed on a curated dataset covering the 14 target
categories listed in Table~\ref{tab:labels}, using
\texttt{strict=False} weight loading to accommodate the replaced
classification head.

        \begin{table}[htbp]
        \caption{14-Class Label Set and Severity Classification}
\label{tab:labels}
\centering
\renewcommand{\arraystretch}{1.2}
        \begin{tabular}{|l|l|}
        \hline
\textbf{Severity} & \textbf{Categories} \\
        \hline
\textsc{Danger} & Abuse, Assault, Explosion, Fighting, \\
        & Shooting, Arson, Robbery \\
        \hline
\textsc{Warn}   & Arrest, Burglary, RoadAccidents, \\
        & Shoplifting, Stealing, Vandalism \\
        \hline
\textsc{Normal} & NonViolence \\
        \hline
\end{tabular}
\end{table}

        During inference, the \texttt{predict\_thread} samples $N = 16$ frames at
uniform temporal stride from the prediction buffer:
        \begin{equation}
\text{step} = \lfloor |\mathcal{B}| / N \rfloor, \quad
\mathcal{S} = \{ f_{\,k \cdot \text{step}} \}_{k=0}^{N-1},
        \end{equation}
where $|\mathcal{B}|$ is the current buffer size. Each sampled frame is
converted from BGR to RGB, resized to $224\times224$, and normalized to a
        PyTorch tensor, yielding an input tensor of shape $[1,\;16,\;3,\;224,\;224]$.
The predicted label and confidence are:
        \begin{equation}
\hat{c} = \arg\max_j\,p_j, \quad
\hat{p} = \max_j\,\text{softmax}(\hat{\mathbf{y}})_j.
\end{equation}
Inference uses \texttt{torch.no\_grad()} to suppress gradient
computation, reducing memory usage and approximately doubling throughput.

\subsection{Explainability: LLaMA 3.1 via Groq API}

To bridge the gap between raw classification outputs and actionable
        operator guidance, SENTINEL AI integrates LLaMA 3.1~8B~\cite{meta2024}
served through the Groq inference API. The LLM is invoked
\textit{exclusively when the predicted label changes} between consecutive
        inference cycles, avoiding redundant API calls. The prompt supplies the
model with four inputs:
        \begin{itemize}
  \item Detected activity type $\hat{c}$
  \item Person count $N_p$ from the YOLO thread
  \item Confidence score $\hat{p}$
  \item Severity tier (CRITICAL THREAT / WARNING)
\end{itemize}
A system instruction constrains the response to two sentences maximum,
beginning with severity level and ending with a recommended action. The
temperature is set to $0.2$ for high-fidelity, low-variance outputs.
For \textit{NonViolence} predictions, a static confirmation message is
substituted without an API call, eliminating latency and cost for the
majority of frames in low-risk environments.

        % ─────────────────────────────────────────────────────────────────────────────
        \section{Experimental Results}
% ─────────────────────────────────────────────────────────────────────────────

        \subsection{Classification Performance}

The fine-tuned TimesFormer was evaluated on a fully held-out test set
comprising videos with zero overlap with the training split.
        Fig.~\ref{fig:confusion} presents both raw-count and row-normalized
confusion matrices across all 14 classes.

\begin{figure}[htbp]
        \centering
\includegraphics[width=\columnwidth]{fig2_confusion_matrix.png}
        \caption{TimesFormer 14-class confusion matrices (raw counts, left; row
    normalized, right). Perfect recall (1.00) is achieved on 12 of 14
    classes. Minor confusion occurs between Abuse/RoadAccidents (0.05) and
    NonViolence/Fighting (0.05). No DANGER class is misclassified as
            NonViolence.}
\label{fig:confusion}
\end{figure}

The model achieves perfect per-class recall on 12 of 14 categories,
including all seven DANGER-tier events. The two non-perfect classes
        (Abuse, recall~=~0.95; NonViolence, recall~=~0.95) exhibit minor
confusion attributable to similar gross-motion statistics. Crucially,
no DANGER event is misclassified as NonViolence---an essential safety
property for operational deployment.

        \subsection{Generalization Analysis}

Fig.~\ref{fig:gengap} compares training, validation, and true test
accuracy, the latter evaluated on a video-level holdout set with no
overlap with training data.

        \begin{figure}[htbp]
        \centering
\includegraphics[width=\columnwidth]{fig4_generalization_gap.png}
        \caption{Generalization analysis: training accuracy 97.7\%, validation
    accuracy 98.6\%, and true test accuracy 98.8\% (hatched bar, unseen
    video-level holdout). The minimal generalization gap confirms absence of
    overfitting after Epoch~1.}
\label{fig:gengap}
\end{figure}

Training accuracy is 97.7\%, validation accuracy is 98.6\%, and test
accuracy on fully unseen footage reaches 98.8\% after a single fine-tuning
epoch. The small positive gap between validation and test accuracy
indicates that Kinetics-400 pre-trained representations transfer
effectively to the surveillance crime domain without requiring
data-intensive training.

        \subsection{Inference Latency}

Fig.~\ref{fig:latency} shows the per-sequence latency distribution and
steady-state stability profile with warmup excluded.

        \begin{figure}[htbp]
        \centering
\includegraphics[width=\columnwidth]{fig5_inference_latency_fixed.png}
        \caption{TimesFormer inference latency: mean 18.5~ms/sequence, P95 =
        19.9~ms, FPS-equivalent 54.0 (left: distribution; right: steady-state
    stability over 270 sequential inferences). Occasional spikes remain below
    25~ms.}
\label{fig:latency}
\end{figure}

Mean latency is 18.5~ms per 16-frame sequence (P95 = 19.9~ms), yielding a
throughput-equivalent of 54~FPS. The stability plot confirms consistent
latency across 270 sequential inferences with only brief spikes below
25~ms. Combined with the 5-second prediction cycle in the deployed system,
        this confirms that the prediction thread introduces negligible impact on
the 25~FPS video stream delivered to the browser.

\subsection{Summary of Metrics}

Table~\ref{tab:summary} consolidates the key performance metrics.

\begin{table}[htbp]
        \caption{SENTINEL AI Performance Summary}
\label{tab:summary}
\centering
\renewcommand{\arraystretch}{1.2}
        \begin{tabular}{|l|c|l|}
        \hline
\textbf{Metric} & \textbf{Value} & \textbf{Notes} \\
        \hline
Train Accuracy (Epoch 1)  & 97.7\%  & Single epoch fine-tuning \\
Validation Accuracy       & 98.6\%  & Seen video split \\
Test Accuracy (Unseen)    & \textbf{98.8\%}  & No train/test overlap \\
Mean Inference Latency    & 18.5~ms & Per 16-frame sequence \\
P95 Latency               & 19.9~ms & Warmup excluded \\
FPS-Equivalent            & 54.0    & Based on mean latency \\
Perfect-Recall Classes    & 12~/~14 & Incl. all 7 DANGER classes \\
Classification Head       & 14-class & Linear on CLS token \\
        \hline
\end{tabular}
\end{table}

% ─────────────────────────────────────────────────────────────────────────────
        \section{Discussion}
% ─────────────────────────────────────────────────────────────────────────────

        \subsection{Strengths}

SENTINEL AI demonstrates several advantages over prior work. The 98.8\%
test accuracy on completely unseen footage after a single training epoch
demonstrates that TimesFormer's pre-trained spatiotemporal representations
transfer efficiently to the crime recognition domain, substantially
reducing training data and compute requirements. The 18.5~ms mean latency
far exceeds real-time requirements, leaving headroom for multi-camera
scaling. No DANGER-class event is misclassified as NonViolence in the
        entire test set---a critical safety property that binary-only systems
cannot offer by design. The natural-language explanation layer provides
an operator-facing narrative that binary alert systems structurally
cannot, improving operator trust and response time. The FFmpeg-based RTSP
integration demonstrates robust IP camera connectivity that handles
credential-embedded URLs and non-standard RTSP implementations where
OpenCV's native reader fails.

        \subsection{Limitations}

Fine-tuning was performed for a single epoch on a controlled dataset;
additional epochs and data augmentation would likely improve the two
non-perfect recall classes. The LLM explanation introduces external API
latency (typically 200--500~ms per call) not reflected in the 18.5~ms
inference benchmark; a locally hosted quantized model would eliminate
this. The current RTSP URL format targets Dahua cameras and may require
adaptation for other manufacturers. Edge-case conditions such as extreme
occlusion, very low lighting, and fisheye-lens distortion were not
systematically evaluated.

        \subsection{Future Work}

Future directions include: (i)~multi-epoch fine-tuning with data
augmentation and class-balanced sampling; (ii)~deployment of a local
ONNX-quantized LLM to remove the Groq dependency; (iii)~spatial XAI
overlays (attention heat maps) alongside the textual alert for visual
        evidence; (iv)~audio-based anomaly detection as a complementary modality;
(v)~horizontal scaling to multi-camera deployments with a load-balanced
frame scheduler; and (vi)~a user study quantifying the impact of
natural-language explanations on operator response time and false-alarm
handling rate.

        % ─────────────────────────────────────────────────────────────────────────────
        \section{Conclusion}
% ─────────────────────────────────────────────────────────────────────────────

This paper presented SENTINEL AI, a real-time explainable AI framework for
multi-class violence detection in surveillance videos. By combining
YOLOv8n for person detection and frame annotation, a fine-tuned
TimesFormer for 14-class spatiotemporal action recognition, and
        LLaMA 3.1~8B for natural-language security alert generation, the system
simultaneously addresses the three key gaps in prior surveillance AI:
binary-only classification, absence of natural-language explainability,
and lack of multi-source real-time integration. Experimental results
demonstrate 98.8\% test accuracy on unseen footage, 18.5~ms mean
inference latency at a 54~FPS-equivalent throughput, and robust per-class
recall across all high-priority DANGER categories in the 14-class schema.
The multi-threaded, lock-guarded architecture ensures that AI processing,
        video streaming, and user interaction remain fully independent and mutually
non-blocking. SENTINEL AI represents a practical, deployable step toward
trustworthy, actionable, and interpretable AI-assisted surveillance.

        \section*{Acknowledgment}
The authors sincerely thank Mrs. P. Jayasri (Project Guide) for her
continuous guidance and encouragement throughout this project. Gratitude is
also expressed to the faculty of the Department of Computer Science and
Engineering for their valuable feedback during development and review.

\begin{thebibliography}{10}

        \bibitem{khan2025}
H.~Khan, X.~Yuan, L.~Qingge, and K.~Roy,
        ``Violence detection from industrial surveillance videos using deep
learning,''
        \textit{IEEE Transactions on Industrial Informatics}, 2025.
doi:10.1109/10844266.

        \bibitem{wang2025}
Z.~Wang and Y.~Liu,
        ``STAA: Spatio-temporal attention attribution for real-time interpreting
transformer-based AI video models,''
        \textit{IEEE Transactions on Pattern Analysis and Machine Intelligence},
        2025.
doi:10.1109/11020668.

        \bibitem{duja2024}
K.~U.~Duja, I.~A.~Khan, and M.~Alsuhaibani,
        ``Video surveillance anomaly detection: A review on deep learning
benchmarks,''
        \textit{IEEE Access}, 2024.
doi:10.1109/10744017.

        \bibitem{shoaib2023}
M.~Shoaib, A.~Ullah, I.~A.~Abbasi, F.~Algarni, and A.~S.~Khan,
        ``Augmenting the robustness and efficiency of violence detection systems
for surveillance and non-surveillance scenarios,''
        \textit{IEEE Access}, 2023.
doi:10.1109/10304142.

        \bibitem{survey2023}
``A comprehensive survey of machine learning methods for surveillance
videos anomaly detection,''
        \textit{IEEE Access}, 2023.
doi:10.1109/10271300.

        \bibitem{bertasius2021}
G.~Bertasius, H.~Wang, and L.~Torresani,
        ``Is space-time attention all you need for video understanding?''
in \textit{Proc. Int. Conf. Machine Learning (ICML)}, 2021.

        \bibitem{jocher2023}
G.~Jocher \textit{et al.},
        ``Ultralytics YOLOv8,'' 2023.
        [Online]. Available: \texttt{https://github.com/ultralytics/ultralytics}

\bibitem{meta2024}
    Meta AI,
``LLaMA 3.1: Open foundation and fine-tuned chat models,'' 2024.
            [Online]. Available: \texttt{https://ai.meta.com/llama/}

\end{thebibliography}

\end{document}