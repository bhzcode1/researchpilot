# Judge calibration label sheet

Read here, label in human_labels.csv (1 = pass, 0 = fail). Same lines as the rubric judge (evals/judges/prompts.py):

- **human_correctness**: pass if the answer states the key facts of the reference (numbers, names, verdict) and contradicts nothing. Extra correct detail, other wording, length and tone don't matter. Fail if a key fact is missing or wrong, anything contradicts the reference, or only part of a multi-part question is answered.
- **human_groundedness**: pass if every factual claim is in the context (directly or as a plain paraphrase). Ignore PDF noise (hyphenation, ligatures). Fail if any one claim is missing from the context (true outside knowledge still fails), changes a number/name/direction, or merges passages into something none of them says.
- **notes**: one line on why, at least for fails. Dev-row notes become the judge's few-shot reasoning.

## r001 (g005, dev)

**Q:** How many layers are in the Transformer's encoder and decoder stacks?

**Reference:** Both the encoder and the decoder are stacks of N = 6 identical layers.

**Answer:**

Both the Transformer's encoder and decoder stacks are composed of N = 6 identical layers.
- The encoder is a stack of N = 6 identical layers.
- The decoder is also a stack of N = 6 identical layers.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c9" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
Figure 1: The Transformer - model architecture.
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully
connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1,
respectively.
3.1 Encoder and Decoder Stacks
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-
wise fully connected feed-forward network. We employ a residual connection [11] around each of
the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is
LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer
itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding
layers, produce outputs of dimension dmodel = 512.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c10" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
layers, produce outputs of dimension dmodel = 512.
Decoder: The decoder is also composed of a stack of N = 6 identical layers. In addition to the two
sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head
attention over the output of the encoder stack. Similar to the encoder, we employ residual connections
around each of the sub-layers, followed by layer normalization. We also modify the self-attention
sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This
masking, combined with fact that the output embeddings are offset by one position, ensures that the
predictions for position i can depend only on the known outputs at positions less than i.
3.2 Attention
An attention function can be described as mapping a query and a set of key-value pairs to an output,
where the query, keys, values, and output are all vectors. The output is computed as a weighted sum
3
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c6" source="https://arxiv.org/pdf/1706.03762.pdf" page="2">
The Transformer allows for significantly more parallelization and can reach a new state of the art in
translation quality after being trained for as little as twelve hours on eight P100 GPUs.
2 Background
The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU
[16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building
block, computing hidden representations in parallel for all input and output positions. In these models,
the number of operations required to relate signals from two arbitrary input or output positions grows
in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes
it more difficult to learn dependencies between distant positions [12]. In the Transformer this is
reduced to a constant number of operations, albeit at the cost of reduced effective resolution due
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c27" source="https://arxiv.org/pdf/2106.09685.pdf" page="6">
the word embeddings (or equivalently, the activations after the embedding layer) for some special
tokens, we learn the activations after every Transformer layer. The activations computed from pre-
vious layers are simply replaced by trainable ones. The resulting number of trainable parameters is
|Θ| = L×dmodel × (lp + li), where L is the number of Transformer layers.
Adapter tuning as proposed in Houlsby et al. (2019) inserts adapter layers between the self-
attention module (and the MLP module) and the subsequent residual connection. There are two
fully connected layers with biases in an adapter layer with a nonlinearity in between. We call this
original design AdapterH. Recently, Lin et al. (2020) proposed a more efﬁcient design with the
adapter layer applied only after the MLP module and after a LayerNorm. We call it AdapterL. This
is very similar to another deign proposed in Pfeiffer et al. (2021), which we call AdapterP. We also
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c18" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations
for different layer types. n is the sequence length, d is the representation dimension, k is the kernel
size of convolutions and r the size of the neighborhood in restricted self-attention.
Layer Type Complexity per Layer Sequential Maximum Path Length
Operations
Self-Attention O(n2 · d) O(1) O(1)
Recurrent O(n · d2) O(n) O(n)
Convolutional O(k · n · d2) O(1) O(logk(n))
Self-Attention (restricted) O(r · n · d) O(1) O(n/r)
3.5 Positional Encoding
Since our model contains no recurrence and no convolution, in order for the model to make use of the
order of the sequence, we must inject some information about the relative or absolute position of the
tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
</chunk>
```
</details>

## r002 (g001, dev)

**Q:** How many attention heads does the Transformer use, and what is the dimension of each head?

**Reference:** h = 8 parallel attention heads, each with d_k = d_v = d_model/h = 64.

**Answer:**

The original Transformer ("Attention Is All You Need") uses h = 8 parallel attention heads. For each head, the key and value dimensions are dk = dv = dmodel / h = 64, with dmodel = 512. The multi-head attention mechanism projects Q, K, V into these smaller subspaces (each 64-dim) and concatenates the h heads before a final projection.
- The Transformer uses 8 parallel attention heads, with dk = dv = dmodel/h = 64 per head.
- The model dimension dmodel is 512, so each head operates at 512/8 = 64 dimensions.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c14" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
output values. These are concatenated and once again projected, resulting in the final values, as
depicted in Figure 2.
Multi-head attention allows the model to jointly attend to information from different representation
subspaces at different positions. With a single attention head, averaging inhibits this.
MultiHead(Q, K, V ) = Concat(head1, ..., headh)W O
where headi = Attention(QW Q i , KW K i , V W V i )
Where the projections are parameter matrices W Q i ∈ Rdmodel×dk , W K i ∈ Rdmodel×dk , W V i ∈ Rdmodel×dv
and W O ∈ Rhdv ×dmodel .
In this work we employ h = 8 parallel attention layers, or heads. For each of these we use
dk = dv = dmodel/h = 64. Due to the reduced dimension of each head, the total computational cost
is similar to that of single-head attention with full dimensionality.
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c15" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
• In "encoder-decoder attention" layers, the queries come from the previous decoder layer,
and the memory keys and values come from the output of the encoder. This allows every
position in the decoder to attend over all positions in the input sequence. This mimics the
typical encoder-decoder attention mechanisms in sequence-to-sequence models such as
[38, 2, 9].
• The encoder contains self-attention layers. In a self-attention layer all of the keys, values
and queries come from the same place, in this case, the output of the previous layer in the
encoder. Each position in the encoder can attend to all positions in the previous layer of the
encoder.
• Similarly, self-attention layers in the decoder allow each position in the decoder to attend to
all positions in the decoder up to and including that position. We need to prevent leftward
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c14" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
of Transformers has become common and our im-
plementation is almost identical to the original,
we will omit an exhaustive background descrip-
tion of the model architecture and refer readers to
Vaswani et al. (2017) as well as excellent guides
such as “The Annotated Transformer.”2
In this work, we denote the number of layers
(i.e., Transformer blocks) as L, the hidden size as
H, and the number of self-attention heads as A.3
We primarily report results on two model sizes:
BERTBASE (L=12, H=768, A=12, Total Param-
eters=110M) and BERTLARGE (L=24, H=1024,
A=16, Total Parameters=340M).
BERTBASE was chosen to have the same model
size as OpenAI GPT for comparison purposes.
Critically, however, the BERT Transformer uses
bidirectional self-attention, while the GPT Trans-
former uses constrained self-attention where every
token can only attend to context to its left.4
1https://github.com/tensorﬂow/tensor2tensor
2http://nlp.seas.harvard.edu/2018/04/03/attention.html
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c9" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
Figure 1: The Transformer - model architecture.
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully
connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1,
respectively.
3.1 Encoder and Decoder Stacks
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-
wise fully connected feed-forward network. We employ a residual connection [11] around each of
the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is
LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer
itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding
layers, produce outputs of dimension dmodel = 512.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c2" source="https://arxiv.org/pdf/1706.03762.pdf" page="1">
large and limited training data.
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models and
has been crucially involved in every aspect of this work. Noam proposed scaled dot-product attention, multi-head
attention and the parameter-free position representation and became the other person involved in nearly every
detail. Niki designed, implemented, tuned and evaluated countless model variants in our original codebase and
tensor2tensor. Llion also experimented with novel model variants, was responsible for our initial codebase, and
efficient inference and visualizations. Lukasz and Aidan spent countless long days designing various parts of and
implementing tensor2tensor, replacing our earlier codebase, greatly improving results and massively accelerating
our research.
†Work performed while at Google Brain.
</chunk>
```
</details>

## r003 (g022, test)

**Q:** Which attention weight matrices does LoRA adapt in most experiments, and which choice performed best?

**Reference:** W_q and W_v; adapting both gave the best overall performance for a fixed parameter budget.

**Answer:**

In the LoRA experiments (GPT-3 175B), the authors limit adaptation to the self-attention weight matrices (Wq, Wk, Wv, Wo) and freeze the MLP modules. The choice that performed best was adapting both Wq and Wv, which achieved the highest validation accuracy on WikiSQL (73.7) and tied for the best on MultiNLI (91.3) under the same 18M trainable-parameter budget. The paper notes this suggests even a small rank (r=4) captures enough information in ∆W that adapting two weight matrices is preferable to adapting a single type with a larger rank.
- LoRA's experiments focus on the four self-attention weight matrices (Wq, Wk, Wv, Wo), while the MLP modules are frozen.
- Adapting both Wq and Wv gives the best performance overall, outperforming single-matrix choices like Wq or Wk.
- With 18M trainable parameters, Wq,Wv (r=4) scored 73.7 on WikiSQL and 91.3 on MultiNLI, the top WikiSQL result and tied top MultiNLI result among listed configurations.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c43" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
to maximize downstream performance? 2) Is the “optimal” adaptation matrix ∆W really rank-
deﬁcient? If so, what is a good rank to use in practice? 3) What is the connection between ∆W and
W ? Does ∆W highly correlate with W ? How large is ∆W comparing to W ?
We believe that our answers to question (2) and (3) shed light on the fundamental principles of using
pre-trained language models for downstream tasks, which is a critical topic in NLP.
7.1 WHICH WEIGHT MATRICES IN TRANSFORMER SHOULD WE APPLY LORA TO?
Given a limited parameter budget, which types of weights should we adapt with LoRA to obtain
the best performance on downstream tasks? As mentioned in Section 4.2, we only consider weight
matrices in the self-attention module. We set a parameter budget of 18M (roughly 35MB if stored
in FP16) on GPT-3 175B, which corresponds to r = 8 if we adapt one type of attention weights or
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c19" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
guarantees that we do not introduce any additional latency during inference compared to a ﬁne-tuned
model by construction.
4.2 APPLYING LORA TO TRANSFORMER
In principle, we can apply LoRA to any subset of weight matrices in a neural network to reduce the
number of trainable parameters. In the Transformer architecture, there are four weight matrices in
the self-attention module (Wq,Wk,Wv,Wo) and two in the MLP module. We treat Wq (or Wk, Wv)
as a single matrix of dimension dmodel×dmodel, even though the output dimension is usually sliced
into attention heads. We limit our study to only adapting the attention weights for downstream
tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity
and parameter-efﬁciency.We further study the effect on adapting different types of attention weight
matrices in a Transformer in Section 7.1. We leave the empirical investigation of adapting the MLP
layers, LayerNorm layers, and biases to a future work.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c5" source="https://arxiv.org/pdf/2106.09685.pdf" page="2">
adaptation instead, while keeping the pre-trained weights frozen, as shown in Figure 1. Using GPT-3
175B as an example, we show that a very low rank (i.e., r in Figure 1 can be one or two) sufﬁces even
when the full rank (i.e., d) is as high as 12,288, making LoRA both storage- and compute-efﬁcient.
LoRA possesses several key advantages.
• A pre-trained model can be shared and used to build many small LoRA modules for dif-
ferent tasks. We can freeze the shared model and efﬁciently switch tasks by replacing the
matrices A and B in Figure 1, reducing the storage requirement and task-switching over-
head signiﬁcantly.
• LoRA makes training more efﬁcient and lowers the hardware barrier to entry by up to 3
times when using adaptive optimizers since we do not need to calculate the gradients or
maintain the optimizer states for most parameters. Instead, we only optimize the injected,
much smaller low-rank matrices.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c46" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
Table 6 shows that, surprisingly, LoRA already performs competitively with a very small r (more
so for {Wq,Wv} than just Wq). This suggests the update matrix ∆W could have a very small
“intrinsic rank”.6 To further support this ﬁnding, we check the overlap of the subspaces learned by
different choices of r and by different random seeds. We argue that increasing r does not cover a
more meaningful subspace, which suggests that a low-rank adaptation matrix is sufﬁcient.
6However, we do not expect a small r to work for every task or dataset. Consider the following thought
experiment: if the downstream task were in a different language than the one used for pre-training, retraining
the entire model (similar to LoRA with r = dmodel) could certainly outperform LoRA with a small r.
10
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c44" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
# of Trainable Parameters = 18M
Weight Type Wq Wk Wv Wo Wq,Wk Wq,Wv Wq,Wk,Wv,Wo
Rank r 8 8 8 8 4 4 2
WikiSQL (±0.5%) 70.4 70.0 73.0 73.2 71.4 73.7 73.7
MultiNLI (±0.1%) 91.0 90.8 91.0 91.3 91.3 91.3 91.7
Table 5: Validation accuracy on WikiSQL and MultiNLI after applying LoRA to different types of
attention weights in GPT-3, given the same number of trainable parameters. Adapting both Wq and
Wv gives the best performance overall. We ﬁnd the standard deviation across random seeds to be
consistent for a given dataset, which we report in the ﬁrst column.
Note that putting all the parameters in ∆Wq or ∆Wk results in signiﬁcantly lower performance,
while adapting both Wq and Wv yields the best result. This suggests that even a rank of four
captures enough information in ∆W such that it is preferable to adapt more weight matrices than
adapting a single type of weights with a larger rank.
</chunk>
```
</details>

## r004 (g011, dev)

**Q:** What GLUE score and SQuAD v1.1 Test F1 does BERT report?

**Reference:** GLUE score 80.5% (7.7 point absolute improvement) and SQuAD v1.1 Test F1 93.2.

**Answer:**

BERT (specifically BERT_LARGE) reports a GLUE score of 80.5 and a SQuAD v1.1 Test F1 of 93.2. These headline numbers are stated in the abstract (BERT_LARGE GLUE 80.5; SQuAD v1.1 Test F1 93.2) and corroborated in the results tables and body text on pages 6–7.
- BERT obtains a GLUE score of 80.5 and a SQuAD v1.1 question answering Test F1 of 93.2.
- On the official GLUE leaderboard, BERT_LARGE obtains a score of 80.5.
- Table 2 shows the SQuAD v1.1 result of Test F1 93.2 for BERT_LARGE (Ensemble + TriviaQA).

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c29" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
GLUE leaderboard10, BERTLARGE obtains a score
of 80.5, compared to OpenAI GPT, which obtains
72.8 as of the date of writing.
We ﬁnd that BERTLARGE signiﬁcantly outper-
forms BERTBASE across all tasks, especially those
with very little training data. The effect of model
size is explored more thoroughly in Section 5.2.
4.2 SQuAD v1.1
The Stanford Question Answering Dataset
(SQuAD v1.1) is a collection of 100k crowd-
sourced question/answer pairs (Rajpurkar et al.,
2016). Given a question and a passage from
9The GLUE data set distribution does not include the Test
labels, and we only made a single GLUE evaluation server
submission for each of BERTBASE and BERTLARGE.
10https://gluebenchmark.com/leaderboard
Wikipedia containing the answer, the task is to
predict the answer text span in the passage.
As shown in Figure 1, in the question answer-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c32" source="https://arxiv.org/pdf/1810.04805.pdf" page="7">
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human - - 82.3 91.2
#1 Ensemble - nlnet - - 86.0 91.7
#2 Ensemble - QANet - - 84.5 90.5
Published
BiDAF+ELMo (Single) - 85.6 - 85.8
R.M. Reader (Ensemble) 81.2 87.9 82.3 88.5
Ours
BERTBASE (Single) 80.8 88.5 - -
BERTLARGE (Single) 84.1 90.9 - -
BERTLARGE (Ensemble) 85.8 91.8 - -
BERTLARGE (Sgl.+TriviaQA) 84.2 91.1 85.1 91.8
BERTLARGE (Ens.+TriviaQA) 86.2 92.2 87.4 93.2
Table 2: SQuAD 1.1 results. The BERT ensemble
is 7x systems which use different pre-training check-
points and ﬁne-tuning seeds.
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human 86.3 89.0 86.9 89.5
#1 Single - MIR-MRC (F-Net) - - 74.8 78.0
#2 Single - nlnet - - 74.2 77.1
Published
unet (Ensemble) - - 71.4 74.9
SLQA+ (Single) - 71.4 74.4
Ours
BERTLARGE (Single) 78.7 81.9 80.0 83.1
Table 3: SQuAD 2.0 results. We exclude entries that
use BERT as one of their components.
tuning data, we only lose 0.1-0.4 F1, still outper-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c33" source="https://arxiv.org/pdf/1810.04805.pdf" page="7">
Table 3: SQuAD 2.0 results. We exclude entries that
use BERT as one of their components.
tuning data, we only lose 0.1-0.4 F1, still outper-
forming all existing systems by a wide margin.12
4.3 SQuAD v2.0
The SQuAD 2.0 task extends the SQuAD 1.1
problem deﬁnition by allowing for the possibility
that no short answer exists in the provided para-
graph, making the problem more realistic.
We use a simple approach to extend the SQuAD
v1.1 BERT model for this task. We treat ques-
tions that do not have an answer as having an an-
swer span with start and end at the [CLS] to-
ken. The probability space for the start and end
answer span positions is extended to include the
position of the [CLS] token. For prediction, we
compare the score of the no-answer span: snull =
S·C + E·C to the score of the best non-null span
12The TriviaQA data we used consists of paragraphs from
TriviaQA-Wiki formed of the ﬁrst 400 tokens in documents,
that contain at least one of the provided possible answers.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c1" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
sults on eleven natural language processing
tasks, including pushing the GLUE score to
80.5% (7.7% point absolute improvement),
MultiNLI accuracy to 86.7% (4.6% absolute
improvement), SQuAD v1.1 question answer-
ing Test F1 to 93.2 (1.5 point absolute im-
provement) and SQuAD v2.0 Test F1 to 83.1
(5.1 point absolute improvement).
1 Introduction
Language model pre-training has been shown to
be effective for improving many natural language
processing tasks (Dai and Le, 2015; Peters et al.,
2018a; Radford et al., 2018; Howard and Ruder,
2018). These include sentence-level tasks such as
natural language inference (Bowman et al., 2015;
Williams et al., 2018) and paraphrasing (Dolan
and Brockett, 2005), which aim to predict the re-
lationships between sentences by analyzing them
holistically, as well as token-level tasks such as
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c28" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
We use a batch size of 32 and ﬁne-tune for 3
epochs over the data for all GLUE tasks. For each
task, we selected the best ﬁne-tuning learning rate
(among 5e-5, 4e-5, 3e-5, and 2e-5) on the Dev set.
Additionally, for BERTLARGE we found that ﬁne-
tuning was sometimes unstable on small datasets,
so we ran several random restarts and selected the
best model on the Dev set. With random restarts,
we use the same pre-trained checkpoint but per-
form different ﬁne-tuning data shufﬂing and clas-
siﬁer layer initialization.9
Results are presented in Table 1. Both
BERTBASE and BERTLARGE outperform all sys-
tems on all tasks by a substantial margin, obtaining
4.5% and 7.0% respective average accuracy im-
provement over the prior state of the art. Note that
BERTBASE and OpenAI GPT are nearly identical
in terms of model architecture apart from the at-
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
</chunk>
```
</details>

## r005 (g004, test)

**Q:** Why did the Transformer authors choose sinusoidal positional encodings over learned positional embeddings?

**Reference:** Both gave nearly identical results; sinusoids were chosen because they may let the model extrapolate to sequences longer than those seen in training.

**Answer:**

The Transformer authors chose sinusoidal (fixed) positional encodings over learned positional embeddings primarily because they hypothesized this form would allow the model to extrapolate to sequence lengths longer than those encountered during training. They had also experimented with learned positional embeddings and found that the two versions produced nearly identical results on their main tasks, so the extrapolation property was the deciding factor. They additionally noted they chose the sinusoidal function because they hypothesized it would let the model easily learn to attend by relative positions, since PE(pos+k) can be represented as a linear function of PE(pos) for any fixed offset k.
- The authors chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than those seen during training; learned embeddings produced nearly identical results otherwise.
- The sinusoidal function was chosen because it would let the model easily learn to attend by relative positions, as PE(pos+k) is a linear function of PE(pos) for fixed offset k.
- Replacing sinusoidal positional encoding with learned positional embeddings yielded nearly identical results to the base model.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c19" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
as the embeddings, so that the two can be summed. There are many choices of positional encodings,
learned and fixed [9].
In this work, we use sine and cosine functions of different frequencies:
P E(pos,2i) = sin(pos/100002i/dmodel )
P E(pos,2i+1) = cos(pos/100002i/dmodel )
where pos is the position and i is the dimension. That is, each dimension of the positional encoding
corresponds to a sinusoid. The wavelengths form a geometric progression from 2π to 10000 · 2π. We
chose this function because we hypothesized it would allow the model to easily learn to attend by
relative positions, since for any fixed offset k, P Epos+k can be represented as a linear function of
P Epos.
We also experimented with using learned positional embeddings [9] instead, and found that the two
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c32" source="https://arxiv.org/pdf/1706.03762.pdf" page="9">
sinusoidal positional encoding with learned positional embeddings [9], and observe nearly identical
results to the base model.
6.3 English Constituency Parsing
To evaluate if the Transformer can generalize to other tasks we performed experiments on English
constituency parsing. This task presents specific challenges: the output is subject to strong structural
constraints and is significantly longer than the input. Furthermore, RNN sequence-to-sequence
models have not been able to attain state-of-the-art results in small-data regimes [37].
We trained a 4-layer transformer with dmodel = 1024 on the Wall Street Journal (WSJ) portion of the
Penn Treebank [25], about 40K training sentences. We also trained it in a semi-supervised setting,
using the larger high-confidence and BerkleyParser corpora from with approximately 17M sentences
[37]. We used a vocabulary of 16K tokens for the WSJ only setting and a vocabulary of 32K tokens
for the semi-supervised setting.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c2" source="https://arxiv.org/pdf/1706.03762.pdf" page="1">
large and limited training data.
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models and
has been crucially involved in every aspect of this work. Noam proposed scaled dot-product attention, multi-head
attention and the parameter-free position representation and became the other person involved in nearly every
detail. Niki designed, implemented, tuned and evaluated countless model variants in our original codebase and
tensor2tensor. Llion also experimented with novel model variants, was responsible for our initial codebase, and
efficient inference and visualizations. Lukasz and Aidan spent countless long days designing various parts of and
implementing tensor2tensor, replacing our earlier codebase, greatly improving results and massively accelerating
our research.
†Work performed while at Google Brain.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c6" source="https://arxiv.org/pdf/1706.03762.pdf" page="2">
The Transformer allows for significantly more parallelization and can reach a new state of the art in
translation quality after being trained for as little as twelve hours on eight P100 GPUs.
2 Background
The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU
[16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building
block, computing hidden representations in parallel for all input and output positions. In these models,
the number of operations required to relate signals from two arbitrary input or output positions grows
in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes
it more difficult to learn dependencies between distant positions [12]. In the Transformer this is
reduced to a constant number of operations, albeit at the cost of reduced effective resolution due
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c20" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
because it may allow the model to extrapolate to sequence lengths longer than the ones encountered
during training.
4 Why Self-Attention
In this section we compare various aspects of self-attention layers to the recurrent and convolu-
tional layers commonly used for mapping one variable-length sequence of symbol representations
(x1, ..., xn) to another sequence of equal length (z1, ..., zn), with xi, zi ∈ Rd, such as a hidden
layer in a typical sequence transduction encoder or decoder. Motivating our use of self-attention we
consider three desiderata.
One is the total computational complexity per layer. Another is the amount of computation that can
be parallelized, as measured by the minimum number of sequential operations required.
The third is the path length between long-range dependencies in the network. Learning long-range
</chunk>
```
</details>

## r006 (g023, dev)

**Q:** How much does LoRA reduce VRAM and checkpoint size for GPT-3 175B?

**Reference:** Training VRAM from 1.2TB to 350GB, and checkpoint size from 350GB to 35MB (r = 4, query and value only).

**Answer:**

For GPT-3 175B, LoRA reduces training VRAM consumption from 1.2TB down to 350GB. With r = 4 and only the query and value projection matrices adapted, the checkpoint size is reduced by roughly 10,000×, from 350GB to 35MB.
- LoRA reduces GPT-3 175B training VRAM from 1.2TB to 350GB.
- With r = 4 adapting only query and value projections, checkpoint size drops ~10,000× from 350GB to 35MB.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c20" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
layers, LayerNorm layers, and biases to a future work.
Practical Beneﬁts and Limitations. The most signiﬁcant beneﬁt comes from the reduction in
memory and storage usage. For a large Transformer trained with Adam, we reduce that VRAM
usage by up to 2/3 if r ≪ dmodel as we do not need to store the optimizer states for the frozen
parameters. On GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to
350GB. With r = 4 and only the query and value projection matrices being adapted, the checkpoint
size is reduced by roughly 10,000× (from 350GB to 35MB)4. This allows us to train with signiﬁ-
cantly fewer GPUs and avoid I/O bottlenecks. Another beneﬁt is that we can switch between tasks
while deployed at a much lower cost by only swapping the LoRA weights as opposed to all the
parameters. This allows for the creation of many customized models that can be swapped in and out
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c21" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
during training on GPT-3 175B compared to full ﬁne-tuning5 as we do not need to calculate the
gradient for the vast majority of the parameters.
LoRA also has its limitations. For example, it is not straightforward to batch inputs to different tasks
with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate
additional inference latency. Though it is possible to not merge the weights and dynamically choose
the LoRA modules to use for samples in a batch for scenarios where latency is not critical.
5 EMPIRICAL EXPERIMENTS
We evaluate the downstream task performance of LoRA on RoBERTa (Liu et al., 2019), De-
BERTa (He et al., 2021), and GPT-2 (Radford et al., b), before scaling up to GPT-3 175B (Brown
et al., 2020). Our experiments cover a wide range of tasks, from natural language understanding
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c82" source="https://arxiv.org/pdf/2106.09685.pdf" page="19">
in Li & Liang (2021). Accordingly, we also tune the above hyperparameters for LoRA. We report the
mean over 3 random seeds; the result for each run is taken from the best epoch. The hyperparameters
used for LoRA in GPT-2 are listed in Table 11. For those used for other baselines, see Li & Liang
(2021).
D.4 GPT-3
For all GPT-3 experiments, we train using AdamW (Loshchilov & Hutter, 2017) for 2 epochs with
a batch size of 128 samples and a weight decay factor of 0.1. We use a sequence length of 384 for
19
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c34" source="https://arxiv.org/pdf/2106.09685.pdf" page="8">
5.5 SCALING UP TO GPT-3 175B
As a ﬁnal stress test for LoRA, we scale up to GPT-3 with 175 billion parameters. Due to the high
training cost, we only report the typical standard deviation for a given task over random seeds, as
opposed to providing one for every entry. See Section D.4 for details on the hyperparameters used.
As shown in Table 4, LoRA matches or exceeds the ﬁne-tuning baseline on all three datasets. Note
that not all methods beneﬁt monotonically from having more trainable parameters, as shown in Fig-
ure 2. We observe a signiﬁcant performance drop when we use more than 256 special tokens for
preﬁx-embedding tuning or more than 32 special tokens for preﬁx-layer tuning. This corroborates
similar observations in Li & Liang (2021). While a thorough investigation into this phenomenon
is out-of-scope for this work, we suspect that having more special tokens causes the input distri-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c79" source="https://arxiv.org/pdf/2106.09685.pdf" page="18">
we tune learning rate, dropout probability, warm-up steps, and batch size. We use the same model
sequence length used by (He et al., 2021) to keep our comparison fair. Following He et al. (2021),
we initialize the LoRA modules to our best MNLI checkpoint when adapting to MRPC, RTE, and
STS-B, instead of the usual initialization; the pre-trained model stays frozen for all tasks. We report
the median over 5 random seeds; the result for each run is taken from the best epoch. See the
hyperparameters used in our runs in Table 10.
18
</chunk>
```
</details>

## r007 (g010, test)

**Q:** What hardware was used to pre-train BERT and how long did it take?

**Reference:** BERT-base on 4 Cloud TPUs (16 chips), BERT-large on 16 Cloud TPUs (64 chips); each pre-training took 4 days.

**Answer:**

According to the BERT paper (arXiv:1810.04805), pre-training was performed on Cloud TPUs. BERTBASE was trained on 4 Cloud TPUs in Pod configuration (16 TPU chips total), while BERTLARGE was trained on 16 Cloud TPUs (64 TPU chips total). Each pre-training run took 4 days to complete.
- BERTBASE pre-training used 4 Cloud TPUs in Pod configuration (16 TPU chips total), while BERTLARGE used 16 Cloud TPUs (64 TPU chips total), and each pre-training took 4 days to complete.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c68" source="https://arxiv.org/pdf/1810.04805.pdf" page="13">
training loss is the sum of the mean masked LM
likelihood and the mean next sentence prediction
likelihood.
Training of BERTBASE was performed on 4
Cloud TPUs in Pod conﬁguration (16 TPU chips
total).13 Training of BERTLARGE was performed
on 16 Cloud TPUs (64 TPU chips total). Each pre-
training took 4 days to complete.
Longer sequences are disproportionately expen-
sive because attention is quadratic to the sequence
length. To speed up pretraing in our experiments,
we pre-train the model with sequence length of
128 for 90% of the steps. Then, we train the rest
10% of the steps of sequence of 512 to learn the
positional embeddings.
A.3 Fine-tuning Procedure
For ﬁne-tuning, most model hyperparameters are
the same as in pre-training, with the exception of
the batch size, learning rate, and number of train-
ing epochs. The dropout probability was always
kept at 0.1. The optimal hyperparameter values
are task-speciﬁc, but we found the following range
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c11" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
BERT BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Question Paragraph
Start/End Span
BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Masked Sentence A Masked Sentence B
Pre-training Fine-Tuning
NSP Mask LM Mask LM
Unlabeled Sentence A and B Pair 
SQuAD
Question Answer Pair
NERMNLI
Figure 1: Overall pre-training and ﬁne-tuning procedures for BERT. Apart from output layers, the same architec-
tures are used in both pre-training and ﬁne-tuning. The same pre-trained model parameters are used to initialize
models for different down-stream tasks. During ﬁne-tuning, all parameters are ﬁne-tuned. [CLS] is a special
symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating ques-
tions/answers).
ing and auto-encoder objectives have been used
for pre-training such models (Howard and Ruder,
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c72" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
• GPT used the same learning rate of 5e-5 for
all ﬁne-tuning experiments; BERT chooses a
task-speciﬁc ﬁne-tuning learning rate which
performs the best on the development set.
To isolate the effect of these differences, we per-
form ablation experiments in Section 5.1 which
demonstrate that the majority of the improvements
are in fact coming from the two pre-training tasks
and the bidirectionality they enable.
A.5 Illustrations of Fine-tuning on Different
Tasks
The illustration of ﬁne-tuning BERT on different
tasks can be seen in Figure 4. Our task-speciﬁc
models are formed by incorporating BERT with
one additional output layer, so a minimal num-
ber of parameters need to be learned from scratch.
Among the tasks, (a) and (b) are sequence-level
tasks while (c) and (d) are token-level tasks. In
the ﬁgure, E represents the input embedding, Ti
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c62" source="https://arxiv.org/pdf/1810.04805.pdf" page="12">
dinov, Raquel Urtasun, Antonio Torralba, and Sanja
Fidler. 2015. Aligning books and movies: Towards
story-like visual explanations by watching movies
and reading books. In Proceedings of the IEEE
international conference on computer vision, pages
19–27.
Appendix for “BERT: Pre-training of
Deep Bidirectional Transformers for
Language Understanding”
We organize the appendix into three sections:
• Additional implementation details for BERT
are presented in Appendix A;
• Additional details for our experiments are
presented in Appendix B; and
• Additional ablation studies are presented in
Appendix C.
We present additional ablation studies for
BERT including:
– Effect of Number of Training Steps; and
– Ablation for Different Masking Proce-
dures.
A Additional Details for BERT
A.1 Illustration of the Pre-training Tasks
We provide examples of the pre-training tasks in
the following.
Masked LM and the Masking Procedure As-
suming the unlabeled sentence is my dog is
</chunk>
```
</details>

## r008 (g007, test)

**Q:** What corpora was BERT pre-trained on?

**Reference:** BooksCorpus (800M words) and English Wikipedia (2,500M words, text passages only).

**Answer:**

BERT was pre-trained on the BooksCorpus (800M words) and Wikipedia (2,500M words). The BERT paper states this explicitly when comparing its training setup to OpenAI GPT, which was trained only on BooksCorpus.
- BERT was pre-trained on the BooksCorpus (800M words) and Wikipedia (2,500M words).

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c0" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
BERT: Pre-training of Deep Bidirectional Transformers for
Language Understanding
Jacob Devlin Ming-Wei Chang Kenton Lee Kristina Toutanova
Google AI Language
{jacobdevlin,mingweichang,kentonl,kristout}@google.com
Abstract
We introduce a new language representa-
tion model called BERT, which stands for
Bidirectional Encoder Representations from
Transformers. Unlike recent language repre-
sentation models (Peters et al., 2018a; Rad-
ford et al., 2018), BERT is designed to pre-
train deep bidirectional representations from
unlabeled text by jointly conditioning on both
left and right context in all layers. As a re-
sult, the pre-trained BERT model can be ﬁne-
tuned with just one additional output layer
to create state-of-the-art models for a wide
range of tasks, such as question answering and
language inference, without substantial task-
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c11" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
BERT BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Question Paragraph
Start/End Span
BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Masked Sentence A Masked Sentence B
Pre-training Fine-Tuning
NSP Mask LM Mask LM
Unlabeled Sentence A and B Pair 
SQuAD
Question Answer Pair
NERMNLI
Figure 1: Overall pre-training and ﬁne-tuning procedures for BERT. Apart from output layers, the same architec-
tures are used in both pre-training and ﬁne-tuning. The same pre-trained model parameters are used to initialize
models for different down-stream tasks. During ﬁne-tuning, all parameters are ﬁne-tuned. [CLS] is a special
symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating ques-
tions/answers).
ing and auto-encoder objectives have been used
for pre-training such models (Howard and Ruder,
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c17" source="https://arxiv.org/pdf/1810.04805.pdf" page="4">
single sequence. We differentiate the sentences in
two ways. First, we separate them with a special
token ([SEP]). Second, we add a learned embed-
ding to every token indicating whether it belongs
to sentence A or sentence B. As shown in Figure 1,
we denote input embedding as E, the ﬁnal hidden
vector of the special [CLS] token as C ∈ RH ,
and the ﬁnal hidden vector for the ith input token
as Ti ∈ RH .
For a given token, its input representation is
constructed by summing the corresponding token,
segment, and position embeddings. A visualiza-
tion of this construction can be seen in Figure 2.
3.1 Pre-training BERT
Unlike Peters et al. (2018a) and Radford et al.
(2018), we do not use traditional left-to-right or
right-to-left language models to pre-train BERT.
Instead, we pre-train BERT using two unsuper-
vised tasks, described in this section. This step
is presented in the left part of Figure 1.
Task #1: Masked LM Intuitively, it is reason-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c6" source="https://arxiv.org/pdf/1810.04805.pdf" page="2">
• We show that pre-trained representations reduce
the need for many heavily-engineered task-
speciﬁc architectures. BERT is the ﬁrst ﬁne-
tuning based representation model that achieves
state-of-the-art performance on a large suite
of sentence-level and token-level tasks, outper-
forming many task-speciﬁc architectures.
• BERT advances the state of the art for eleven
NLP tasks. The code and pre-trained mod-
els are available at https://github.com/
google-research/bert.
2 Related Work
There is a long history of pre-training general lan-
guage representations, and we brieﬂy review the
most widely-used approaches in this section.
2.1 Unsupervised Feature-based Approaches
Learning widely applicable representations of
words has been an active area of research for
decades, including non-neural (Brown et al., 1992;
Ando and Zhang, 2005; Blitzer et al., 2006) and
neural (Mikolov et al., 2013; Pennington et al.,
2014) methods. Pre-trained word embeddings
</chunk>
```
</details>

## r009 (g014, dev)

**Q:** Which retriever and generator does RAG use?

**Reference:** A DPR bi-encoder retriever (BERT-base document and query encoders) and a BART-large seq2seq generator.

**Answer:**

RAG uses a Dense Passage Retriever (DPR) as its retriever and BART as its seq2seq generator. The DPR is a bi-encoder based on BERTBASE that returns top-K documents given a query, and BART conditions on those retrieved documents together with the input to generate the output sequence.
- RAG uses DPR (Dense Passage Retriever) as its retriever and BART as its seq2seq generator.
- The retriever is based on DPR, a bi-encoder architecture using BERTBASE encoders for both documents and queries, solving a Maximum Inner Product Search problem.
- Both the generator (BART) and retriever (DPR) are jointly learned during fine-tuning on any seq2seq task.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c34" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
[33, 59, 39], we also investigate generation diversity by calculating the ratio of distinct ngrams to
total ngrams generated by different models. Table 5 shows that RAG-Sequence’s generations are
more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing
any diversity-promoting decoding.
Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.
To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever
during training. As shown in Table 6, learned retrieval improves results for all tasks.
We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace
RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c24" source="https://arxiv.org/pdf/2005.11401.pdf" page="5">
4 Results
4.1 Open-domain Question Answering
Table 1 shows results for RAG along with state-of-the-art models. On all four open-domain QA
tasks, RAG sets a new state of the art (only on the T5-comparable split for TQA). RAG combines
the generation ﬂexibility of the “closed-book” (parametric only) approaches and the performance of
"open-book" retrieval-based approaches. Unlike REALM and T5+SSM, RAG enjoys strong results
without expensive, specialized “salient span masking” pre-training [20]. It is worth noting that RAG’s
retriever is initialized using DPR’s retriever, which uses retrieval supervision on Natural Questions
and TriviaQA. RAG compares favourably to the DPR QA system, which uses a BERT-based “cross-
encoder” to re-rank documents, along with an extractive reader. RAG demonstrates that neither a
re-ranker nor extractive reader is necessary for state-of-the-art performance.
There are several advantages to generating answers even when it is possible to extract them. Docu-
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c6" source="https://arxiv.org/pdf/2005.11401.pdf" page="2">
retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on
the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with
the input to generate the output. We marginalize the latent documents with a top-K approximation,
either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token
basis (where different documents are responsible for different tokens). Like T5 [51] or BART, RAG
can be ﬁne-tuned on any seq2seq task, whereby both the generator and retriever are jointly learned.
There has been extensive previous work proposing architectures to enrich systems with non-parametric
memory which are trained from scratch for speciﬁc tasks, e.g. memory networks [64, 55], stack-
augmented networks [25] and memory layers [30]. In contrast, we explore a setting where both
parametric and non-parametric memory components are pre-trained and pre-loaded with extensive
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c8" source="https://arxiv.org/pdf/2005.11401.pdf" page="2">
generation, and we ﬁnd that our models generate responses that are more factual, speciﬁc, and
diverse than a BART baseline. For FEVER [56] fact veriﬁcation, we achieve results within 4.3% of
state-of-the-art pipeline models which use strong retrieval supervision. Finally, we demonstrate that
the non-parametric memory can be replaced to update the models’ knowledge as the world changes.1
2 Methods
We explore RAG models, which use the input sequence x to retrieve text documents z and use them
as additional context when generating the target sequence y. As shown in Figure 1, our models
leverage two components: (i) a retriever pη(z|x) with parameters η that returns (top-K truncated)
distributions over text passages given a query x and (ii) a generator pθ(yi|x,z,y1:i−1) parametrized
1Code to run experiments with RAG has been open-sourced as part of the HuggingFace Transform-
ers Library [66] and can be found at https://github.com/huggingface/transformers/blob/master/
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c12" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
pRAG-Token(y|x) ≈
N∏
i
∑
z∈top-k(p(·|x))
pη(z|x)pθ(yi|x,z,y1:i−1)
Finally, we note that RAG can be used for sequence classiﬁcation tasks by considering the target class
as a target sequence of length one, in which case RAG-Sequence and RAG-Token are equivalent.
2.2 Retriever: DPR
The retrieval component pη(z|x) is based on DPR [26]. DPR follows a bi-encoder architecture:
pη(z|x) ∝ exp
(
d(z)⊤q(x) ) d(z) = BERTd(z), q(x) = BERTq(x)
where d(z) is a dense representation of a document produced by a BERTBASE document encoder [8],
and q(x) a query representation produced by a query encoder, also based on BERTBASE. Calculating
top-k(pη(·|x)), the list of k documents z with highest prior probability pη(z|x), is a Maximum Inner
Product Search (MIPS) problem, which can be approximately solved in sub-linear time [23]. We use
a pre-trained bi-encoder from DPR to initialize our retriever and to build the document index. This
</chunk>
```
</details>

## r010 (g019, dev)

**Q:** By how much does LoRA reduce trainable parameters and GPU memory compared to fine-tuning GPT-3 175B?

**Reference:** Trainable parameters by 10,000 times and GPU memory by 3 times.

**Answer:**

Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times.
- LoRA reduces trainable parameters by 10,000x and GPU memory by 3x compared to GPT-3 175B fine-tuning with Adam.
- The ~3x memory/hardware reduction stems from not computing gradients or maintaining optimizer states for most parameters.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c1" source="https://arxiv.org/pdf/2106.09685.pdf" page="1">
layer of the Transformer architecture, greatly reducing the number of trainable pa-
rameters for downstream tasks. Compared to GPT-3 175B ﬁne-tuned with Adam,
LoRA can reduce the number of trainable parameters by 10,000 times and the
GPU memory requirement by 3 times. LoRA performs on-par or better than ﬁne-
tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite hav-
ing fewer trainable parameters, a higher training throughput, and, unlike adapters,
no additional inference latency. We also provide an empirical investigation into
rank-deﬁciency in language model adaptation, which sheds light on the efﬁcacy of
LoRA. We release a package that facilitates the integration of LoRA with PyTorch
models and provide our implementations and model checkpoints for RoBERTa,
DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.
1 INTRODUCTION
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
h
𝐵 = 0
𝐴 = 𝒩(0, 𝜎2)
𝑑
𝑟
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
f(x)
𝑑
Figure 1: Our reparametriza-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c21" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
during training on GPT-3 175B compared to full ﬁne-tuning5 as we do not need to calculate the
gradient for the vast majority of the parameters.
LoRA also has its limitations. For example, it is not straightforward to batch inputs to different tasks
with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate
additional inference latency. Though it is possible to not merge the weights and dynamically choose
the LoRA modules to use for samples in a batch for scenarios where latency is not critical.
5 EMPIRICAL EXPERIMENTS
We evaluate the downstream task performance of LoRA on RoBERTa (Liu et al., 2019), De-
BERTa (He et al., 2021), and GPT-2 (Radford et al., b), before scaling up to GPT-3 175B (Brown
et al., 2020). Our experiments cover a wide range of tasks, from natural language understanding
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c34" source="https://arxiv.org/pdf/2106.09685.pdf" page="8">
5.5 SCALING UP TO GPT-3 175B
As a ﬁnal stress test for LoRA, we scale up to GPT-3 with 175 billion parameters. Due to the high
training cost, we only report the typical standard deviation for a given task over random seeds, as
opposed to providing one for every entry. See Section D.4 for details on the hyperparameters used.
As shown in Table 4, LoRA matches or exceeds the ﬁne-tuning baseline on all three datasets. Note
that not all methods beneﬁt monotonically from having more trainable parameters, as shown in Fig-
ure 2. We observe a signiﬁcant performance drop when we use more than 256 special tokens for
preﬁx-embedding tuning or more than 32 special tokens for preﬁx-layer tuning. This corroborates
similar observations in Li & Liang (2021). While a thorough investigation into this phenomenon
is out-of-scope for this work, we suspect that having more special tokens causes the input distri-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c86" source="https://arxiv.org/pdf/2106.09685.pdf" page="21">
Hyperparameters Fine-Tune PreEmbed PreLayer BitFit AdapterH LoRA
Optimizer AdamW
Batch Size 128
# Epoch 2
Warmup Tokens 250,000
LR Schedule Linear
Learning Rate 5.00E-06 5.00E-04 1.00E-04 1.6E-03 1.00E-04 2.00E-04
Table 12: The training hyperparameters used for different GPT-3 adaption methods. We use the
same hyperparameters for all datasets after tuning learning rate.
rally, we replace them after every Transformer block with an input agnostic vector. Thus, both the
embeddings and subsequent Transformer block activations are treated as trainable parameters. For
more on preﬁx-layer tuning, see Section 5.1.
In Table 15, we show the evaluation results of LoRA+PE and LoRA+PL on WikiSQL and MultiNLI.
First of all, LoRA+PE signiﬁcantly outperforms both LoRA and preﬁx-embedding tuning on
WikiSQL, which indicates that LoRA is somewhat orthogonal to preﬁx-embedding tuning. On
MultiNLI, the combination of LoRA+PE doesn’t perform better than LoRA, possibly because LoRA
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c5" source="https://arxiv.org/pdf/2106.09685.pdf" page="2">
adaptation instead, while keeping the pre-trained weights frozen, as shown in Figure 1. Using GPT-3
175B as an example, we show that a very low rank (i.e., r in Figure 1 can be one or two) sufﬁces even
when the full rank (i.e., d) is as high as 12,288, making LoRA both storage- and compute-efﬁcient.
LoRA possesses several key advantages.
• A pre-trained model can be shared and used to build many small LoRA modules for dif-
ferent tasks. We can freeze the shared model and efﬁciently switch tasks by replacing the
matrices A and B in Figure 1, reducing the storage requirement and task-switching over-
head signiﬁcantly.
• LoRA makes training more efﬁcient and lowers the hardware barrier to entry by up to 3
times when using adaptive optimizers since we do not need to calculate the gradients or
maintain the optimizer states for most parameters. Instead, we only optimize the injected,
much smaller low-rank matrices.
</chunk>
```
</details>

## r011 (g013, test)

**Q:** What is the difference between RAG-Sequence and RAG-Token?

**Reference:** RAG-Sequence uses the same retrieved document to generate the whole output; RAG-Token can use a different document for each target token.

**Answer:**

RAG-Sequence and RAG-Token are two variants of the Retriever-Augmented Generation (RAG) model that differ in how they use retrieved documents to generate text. RAG-Sequence uses the same retrieved document to generate the complete output sequence, treating it as a single latent variable. In contrast, RAG-Token can use a different document for each token in the generated sequence. This distinction is reflected in their decoding strategies: RAG-Sequence requires "Thorough Decoding" (running beam search per document), while RAG-Token can use standard per-token beam search. The paper also notes that RAG-Token tends to perform better on tasks like Jeopardy question generation that require combining information from multiple documents, and RAG-Sequence produces more diverse generations.
- RAG-Sequence uses the same retrieved document to generate the complete sequence, while RAG-Token can use a different document for each target token.
- RAG-Sequence treats the retrieved document as a single latent variable marginalized via a top-K approximation to compute the sequence probability.
- RAG-Sequence requires a special 'Thorough Decoding' procedure because its likelihood does not factorize per-token, requiring beam search for each document separately.
- RAG-Token performs better on tasks requiring combining information from multiple documents, such as Jeopardy question generation.
- RAG-Sequence produces more diverse generations than RAG-Token, though both outperform BART in diversity.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c28" source="https://arxiv.org/pdf/2005.11401.pdf" page="6">
BART generations (see §4.5).
4.3 Jeopardy Question Generation
Table 2 shows that RAG-Token performs better than RAG-Sequence on Jeopardy question generation,
with both models outperforming BART on Q-BLEU-1. 4 shows human evaluation results, over 452
pairs of generations from BART and RAG-Token. Evaluators indicated that BART was more factual
than RAG in only 7.1% of cases, while RAG was more factual in 42.7% of cases, and both RAG and
BART were factual in a further 17% of cases, clearly demonstrating the effectiveness of RAG on
the task over a state-of-the-art generation model. Evaluators also ﬁnd RAG generations to be more
speciﬁc by a large margin. Table 3 shows typical generations from each model.
Jeopardy questions often contain two separate pieces of information, and RAG-Token may perform
best because it can generate responses that combine content from several documents. Figure 2 shows
an example. When generating “Sun”, the posterior is high for document 2 which mentions “The
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c38" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
Open-domain QA results for RAG-Sequence, but performance peaks for RAG-Token at 10 retrieved
documents. Figure 3 (right) shows that retrieving more documents leads to higher Rouge-L for
RAG-Token at the expense of Bleu-1, but the effect is less pronounced for RAG-Sequence.
10 20 30 40 50
KRetrievedDocs
39
40
41
42
43
44NQ Exact Match RAG-Tok
RAG-Seq
10 20 30 40 50
KRetrievedDocs
40
50
60
70
80NQ Answer Recall @ K
RAG-Tok
RAG-Seq
Fixed DPR
BM25
10 20 30 40 50
KRetrievedDocs
48
50
52
54
56Bleu-1 / Rouge-L score
RAG-Tok R-L
RAG-Tok B-1
RAG-Seq R-L
RAG-Seq B-1
Figure 3: Left: NQ performance as more documents are retrieved. Center: Retrieval recall perfor-
mance in NQ. Right: MS-MARCO Bleu-1 and Rouge-L as more documents are retrieved.
5 Related Work
Single-Task Retrieval Prior work has shown that retrieval improves performance across a variety of
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c10" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
by θ that generates a current token based on a context of the previous i− 1 tokens y1:i−1, the original
input x and a retrieved passage z.
To train the retriever and generator end-to-end, we treat the retrieved document as a latent variable.
We propose two models that marginalize over the latent documents in different ways to produce a
distribution over generated text. In one approach, RAG-Sequence, the model uses the same document
to predict each target token. The second approach, RAG-Token, can predict each target token based
on a different document. In the following, we formally introduce both models and then describe the
pη and pθ components, as well as the training and decoding procedure.
2.1 Models
RAG-Sequence Model The RAG-Sequence model uses the same retrieved document to generate
the complete sequence. Technically, it treats the retrieved document as a single latent variable that
is marginalized to get the seq2seq probability p(y|x) via a top-K approximation. Concretely, the
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c16" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
token likelihood, hence we cannot solve it with a single beam search. Instead, we run beam search for
each document z, scoring each hypothesis using pθ(yi|x,z,y1:i−1). This yields a set of hypotheses
Y , some of which may not have appeared in the beams of all documents. To estimate the probability
of an hypothesis y we run an additional forward pass for each document z for which y does not
appear in the beam, multiply generator probability with pη(z|x) and then sum the probabilities across
beams for the marginals. We refer to this decoding procedure as “Thorough Decoding.” For longer
output sequences, |Y| can become large, requiring many forward passes. For more efﬁcient decoding,
we can make a further approximation that pθ(y|x,zi) ≈ 0 where y was not generated during beam
search from x,zi. This avoids the need to run additional forward passes once the candidate set Y has
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c34" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
[33, 59, 39], we also investigate generation diversity by calculating the ratio of distinct ngrams to
total ngrams generated by different models. Table 5 shows that RAG-Sequence’s generations are
more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing
any diversity-promoting decoding.
Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.
To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever
during training. As shown in Table 6, learned retrieval improves results for all tasks.
We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace
RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
</chunk>
```
</details>

## r012 (g017, test)

**Q:** What is index hot-swapping in RAG and why is it useful?

**Reference:** Replacing the non-parametric document index updates the model's knowledge at test time without retraining, unlike parametric-only models such as T5 or BART.

**Answer:**

Index hot-swapping is the ability of RAG, a non-parametric memory model, to update its world knowledge at test time simply by replacing its non-parametric memory index, without any further training. This is useful because parametric-only models like T5 or BART must be retrained to change their behavior as the world changes, whereas RAG can be re-pointed to a newer (or older) index. The paper demonstrates this by building an index from a December 2016 Wikipedia dump and comparing it with a newer December 2018 index, querying a list of 82 world leaders who changed between the dates using the template “Who is {position}?”. RAG answered correctly about 70% of the time using the 2016 index for 2016 leaders and 68% using the 2018 index for 2018 leaders, while accuracy with mismatched indices was low (12% and 4%), showing that swapping the index effectively updates the model's knowledge.
- Index hot-swapping lets RAG update knowledge at test time by swapping its non-parametric memory index, unlike parametric models that need retraining.
- The authors demonstrate hot-swapping by comparing a 2016 Wikipedia dump index against a 2018 index over 82 changed world leaders.
- Swapping the index updates RAG's world knowledge: correct answers with matching indices (~70%/68%) and low accuracy with mismatched indices (12%/4%).

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c35" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
heavily entity-centric and thus well-suited for word overlap-based retrieval. Differentiable retrieval
improves results on all other tasks, especially for Open-Domain QA, where it is crucial.
Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge
can be easily updated at test time. Parametric-only models like T5 or BART need further training to
update their behavior as the world changes. To demonstrate, we build an index using the DrQA [5]
Wikipedia dump from December 2016 and compare outputs from RAG using this index to the newer
index from our main results (December 2018). We prepare a list of 82 world leaders who had changed
7
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c16" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
token likelihood, hence we cannot solve it with a single beam search. Instead, we run beam search for
each document z, scoring each hypothesis using pθ(yi|x,z,y1:i−1). This yields a set of hypotheses
Y , some of which may not have appeared in the beams of all documents. To estimate the probability
of an hypothesis y we run an additional forward pass for each document z for which y does not
appear in the beam, multiply generator probability with pη(z|x) and then sum the probabilities across
beams for the marginals. We refer to this decoding procedure as “Thorough Decoding.” For longer
output sequences, |Y| can become large, requiring many forward passes. For more efﬁcient decoding,
we can make a further approximation that pθ(y|x,zi) ≈ 0 where y was not generated during beam
search from x,zi. This avoids the need to run additional forward passes once the candidate set Y has
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c86" source="https://arxiv.org/pdf/2005.11401.pdf" page="19">
The non-parametric memory index does not consist of trainable parameters, but does consists of 21M
728 dimensional vectors, consisting of 15.3B values. These can be easily be stored at 8-bit ﬂoating
point precision to manage memory and disk footprints.
H Retrieval Collapse
In preliminary experiments, we observed that for some tasks such as story generation [11], the
retrieval component would “collapse” and learn to retrieve the same documents regardless of the
input. In these cases, once retrieval had collapsed, the generator would learn to ignore the documents,
and the RAG model would perform equivalently to BART. The collapse could be due to a less-explicit
requirement for factual knowledge in some tasks, or the longer target sequences, which could result
in less informative gradients for the retriever. Perez et al. [46] also found spurious retrieval results
when optimizing a retrieval component in order to improve performance on downstream tasks.
I Number of instances per dataset
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c37" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
RAG-Token 43.5 54.8 46.5 51.9 17.9 22.6 56.2 49.4 74.5 90.6RAG-Sequence 44.0 55.8 44.9 53.4 15.3 21.5 57.2 47.5
between these dates and use a template “Who is {position}?” (e.g. “Who is the President of Peru?”)
to query our NQ RAG model with each index. RAG answers 70% correctly using the 2016 index for
2016 world leaders and 68% using the 2018 index for 2018 world leaders. Accuracy with mismatched
indices is low (12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders).
This shows we can update RAG’s world knowledge by simply replacing its non-parametric memory.
Effect of Retrieving more documents Models are trained with either 5 or 10 retrieved latent
documents, and we do not observe signiﬁcant differences in performance between them. We have the
ﬂexibility to adjust the number of retrieved documents at test time, which can affect performance and
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c33" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
RAG-S This 14th century work is divided into 3 sections: "Inferno", "Purgatorio" & "Paradiso"
For 2-way classiﬁcation, we compare against Thorne and Vlachos [57], who train RoBERTa [35]
to classify the claim as true or false given the gold evidence sentence. RAG achieves an accuracy
within 2.7% of this model, despite being supplied with only the claim and retrieving its own evidence.
We also analyze whether documents retrieved by RAG correspond to documents annotated as gold
evidence in FEVER. We calculate the overlap in article titles between the top k documents retrieved
by RAG and gold evidence annotations. We ﬁnd that the top retrieved document is from a gold article
in 71% of cases, and a gold article is present in the top 10 retrieved articles in 90% of cases.
4.5 Additional Results
Generation Diversity Section 4.3 shows that RAG models are more factual and speciﬁc than
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
</chunk>
```
</details>

## r013 (g008, dev)

**Q:** What are the sizes of BERT-base and BERT-large?

**Reference:** BERT-base: L=12, H=768, A=12, 110M parameters. BERT-large: L=24, H=1024, A=16, 340M parameters.

**Answer:**

The paper specifies two BERT model configurations and their parameter counts: BERT-base has 110M total parameters (L=12, H=768, A=12), and BERT-large has 340M total parameters (L=24, H=1024, A=16).
- BERT-base has 110M total parameters (L=12, H=768, A=12); BERT-large has 340M total parameters (L=24, H=1024, A=16).
- BERT-base contains 110M parameters and BERT-large contains 340M parameters.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c41" source="https://arxiv.org/pdf/1810.04805.pdf" page="8">
the pre-training tasks. It is also perhaps surpris-
ing that we are able to achieve such signiﬁcant
improvements on top of models which are al-
ready quite large relative to the existing literature.
For example, the largest Transformer explored in
Vaswani et al. (2017) is (L=6, H=1024, A=16)
with 100M parameters for the encoder, and the
largest Transformer we have found in the literature
is (L=64, H=512, A=2) with 235M parameters
(Al-Rfou et al., 2018). By contrast, BERTBASE
contains 110M parameters and BERTLARGE con-
tains 340M parameters.
It has long been known that increasing the
model size will lead to continual improvements
on large-scale tasks such as machine translation
and language modeling, which is demonstrated
by the LM perplexity of held-out training data
shown in Table 6. However, we believe that
this is the ﬁrst work to demonstrate convinc-
ingly that scaling to extreme model sizes also
leads to large improvements on very small scale
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c29" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
GLUE leaderboard10, BERTLARGE obtains a score
of 80.5, compared to OpenAI GPT, which obtains
72.8 as of the date of writing.
We ﬁnd that BERTLARGE signiﬁcantly outper-
forms BERTBASE across all tasks, especially those
with very little training data. The effect of model
size is explored more thoroughly in Section 5.2.
4.2 SQuAD v1.1
The Stanford Question Answering Dataset
(SQuAD v1.1) is a collection of 100k crowd-
sourced question/answer pairs (Rajpurkar et al.,
2016). Given a question and a passage from
9The GLUE data set distribution does not include the Test
labels, and we only made a single GLUE evaluation server
submission for each of BERTBASE and BERTLARGE.
10https://gluebenchmark.com/leaderboard
Wikipedia containing the answer, the task is to
predict the answer text span in the passage.
As shown in Figure 1, in the question answer-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c14" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
of Transformers has become common and our im-
plementation is almost identical to the original,
we will omit an exhaustive background descrip-
tion of the model architecture and refer readers to
Vaswani et al. (2017) as well as excellent guides
such as “The Annotated Transformer.”2
In this work, we denote the number of layers
(i.e., Transformer blocks) as L, the hidden size as
H, and the number of self-attention heads as A.3
We primarily report results on two model sizes:
BERTBASE (L=12, H=768, A=12, Total Param-
eters=110M) and BERTLARGE (L=24, H=1024,
A=16, Total Parameters=340M).
BERTBASE was chosen to have the same model
size as OpenAI GPT for comparison purposes.
Critically, however, the BERT Transformer uses
bidirectional self-attention, while the GPT Trans-
former uses constrained self-attention where every
token can only attend to context to its left.4
1https://github.com/tensorﬂow/tensor2tensor
2http://nlp.seas.harvard.edu/2018/04/03/attention.html
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c11" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
BERT BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Question Paragraph
Start/End Span
BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Masked Sentence A Masked Sentence B
Pre-training Fine-Tuning
NSP Mask LM Mask LM
Unlabeled Sentence A and B Pair 
SQuAD
Question Answer Pair
NERMNLI
Figure 1: Overall pre-training and ﬁne-tuning procedures for BERT. Apart from output layers, the same architec-
tures are used in both pre-training and ﬁne-tuning. The same pre-trained model parameters are used to initialize
models for different down-stream tasks. During ﬁne-tuning, all parameters are ﬁne-tuned. [CLS] is a special
symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating ques-
tions/answers).
ing and auto-encoder objectives have been used
for pre-training such models (Howard and Ruder,
</chunk>
```
</details>

## r014 (g005, dev)

**Q:** How many layers are in the Transformer's encoder and decoder stacks?

**Reference:** Both the encoder and the decoder are stacks of N = 6 identical layers.

**Answer:**

The Transformer's encoder and decoder each consist of a stack of N = 6 identical layers, as stated in the architecture description.
- The Transformer's encoder is composed of a stack of N = 6 identical layers.
- The Transformer's decoder is also composed of a stack of N = 6 identical layers.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c9" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
Figure 1: The Transformer - model architecture.
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully
connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1,
respectively.
3.1 Encoder and Decoder Stacks
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-
wise fully connected feed-forward network. We employ a residual connection [11] around each of
the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is
LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer
itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding
layers, produce outputs of dimension dmodel = 512.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c10" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
layers, produce outputs of dimension dmodel = 512.
Decoder: The decoder is also composed of a stack of N = 6 identical layers. In addition to the two
sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head
attention over the output of the encoder stack. Similar to the encoder, we employ residual connections
around each of the sub-layers, followed by layer normalization. We also modify the self-attention
sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This
masking, combined with fact that the output embeddings are offset by one position, ensures that the
predictions for position i can depend only on the known outputs at positions less than i.
3.2 Attention
An attention function can be described as mapping a query and a set of key-value pairs to an output,
where the query, keys, values, and output are all vectors. The output is computed as a weighted sum
3
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c6" source="https://arxiv.org/pdf/1706.03762.pdf" page="2">
The Transformer allows for significantly more parallelization and can reach a new state of the art in
translation quality after being trained for as little as twelve hours on eight P100 GPUs.
2 Background
The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU
[16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building
block, computing hidden representations in parallel for all input and output positions. In these models,
the number of operations required to relate signals from two arbitrary input or output positions grows
in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes
it more difficult to learn dependencies between distant positions [12]. In the Transformer this is
reduced to a constant number of operations, albeit at the cost of reduced effective resolution due
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c27" source="https://arxiv.org/pdf/2106.09685.pdf" page="6">
the word embeddings (or equivalently, the activations after the embedding layer) for some special
tokens, we learn the activations after every Transformer layer. The activations computed from pre-
vious layers are simply replaced by trainable ones. The resulting number of trainable parameters is
|Θ| = L×dmodel × (lp + li), where L is the number of Transformer layers.
Adapter tuning as proposed in Houlsby et al. (2019) inserts adapter layers between the self-
attention module (and the MLP module) and the subsequent residual connection. There are two
fully connected layers with biases in an adapter layer with a nonlinearity in between. We call this
original design AdapterH. Recently, Lin et al. (2020) proposed a more efﬁcient design with the
adapter layer applied only after the MLP module and after a LayerNorm. We call it AdapterL. This
is very similar to another deign proposed in Pfeiffer et al. (2021), which we call AdapterP. We also
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c18" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations
for different layer types. n is the sequence length, d is the representation dimension, k is the kernel
size of convolutions and r the size of the neighborhood in restricted self-attention.
Layer Type Complexity per Layer Sequential Maximum Path Length
Operations
Self-Attention O(n2 · d) O(1) O(1)
Recurrent O(n · d2) O(n) O(n)
Convolutional O(k · n · d2) O(1) O(logk(n))
Self-Attention (restricted) O(r · n · d) O(1) O(n/r)
3.5 Positional Encoding
Since our model contains no recurrence and no convolution, in order for the model to make use of the
order of the sequence, we must inject some information about the relative or absolute position of the
tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
</chunk>
```
</details>

## r015 (g002, test)

**Q:** What BLEU score does the big Transformer reach on WMT 2014 English-to-German?

**Reference:** 28.4 BLEU, more than 2 BLEU above previous best results including ensembles.

**Answer:**

The big Transformer (Transformer (big)) reaches a BLEU score of 28.4 on the WMT 2014 English-to-German translation task, establishing a new state-of-the-art that outperforms previously reported models and ensembles by more than 2.0 BLEU.
- The big Transformer achieves 28.4 BLEU on WMT 2014 English-to-German, a new state-of-the-art.
- Table 2 lists Transformer (big) EN-DE BLEU as 28.4.
- The abstract confirms 28.4 BLEU on WMT 2014 English-to-German.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c27" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
Label Smoothing During training, we employed label smoothing of value ϵls = 0.1 [36]. This
hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.
6 Results
6.1 Machine Translation
On the WMT 2014 English-to-German translation task, the big transformer model (Transformer (big)
in Table 2) outperforms the best previously reported models (including ensembles) by more than 2.0
BLEU, establishing a new state-of-the-art BLEU score of 28.4. The configuration of this model is
listed in the bottom line of Table 3. Training took 3.5 days on 8 P100 GPUs. Even our base model
surpasses all previously published models and ensembles, at a fraction of the training cost of any of
the competitive models.
On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0,
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c26" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models on the
English-to-German and English-to-French newstest2014 tests at a fraction of the training cost.
Model
BLEU Training Cost (FLOPs)
EN-DE EN-FR EN-DE EN-FR
ByteNet [18] 23.75
Deep-Att + PosUnk [39] 39.2 1.0 · 1020
GNMT + RL [38] 24.6 39.92 2.3 · 1019 1.4 · 1020
ConvS2S [9] 25.16 40.46 9.6 · 1018 1.5 · 1020
MoE [32] 26.03 40.56 2.0 · 1019 1.2 · 1020
Deep-Att + PosUnk Ensemble [39] 40.4 8.0 · 1020
GNMT + RL Ensemble [38] 26.30 41.16 1.8 · 1020 1.1 · 1021
ConvS2S Ensemble [9] 26.36 41.29 7.7 · 1019 1.2 · 1021
Transformer (base model) 27.3 38.1 3.3 · 1018
Transformer (big) 28.4 41.8 2.3 · 1019
Residual Dropout We apply dropout [33] to the output of each sub-layer, before it is added to the
sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c28" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
the competitive models.
On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0,
outperforming all of the previously published single models, at less than 1/4 the training cost of the
previous state-of-the-art model. The Transformer (big) model trained for English-to-French used
dropout rate Pdrop = 0.1, instead of 0.3.
For the base models, we used a single model obtained by averaging the last 5 checkpoints, which
were written at 10-minute intervals. For the big models, we averaged the last 20 checkpoints. We
used beam search with a beam size of 4 and length penalty α = 0.6 [38]. These hyperparameters
were chosen after experimentation on the development set. We set the maximum output length during
inference to input length + 50, but terminate early when possible [38].
Table 2 summarizes our results and compares our translation quality and training costs to other model
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c30" source="https://arxiv.org/pdf/1706.03762.pdf" page="9">
Table 3: Variations on the Transformer architecture. Unlisted values are identical to those of the base
model. All metrics are on the English-to-German translation development set, newstest2013. Listed
perplexities are per-wordpiece, according to our byte-pair encoding, and should not be compared to
per-word perplexities.
N dmodel dff h dk dv Pdrop ϵls train PPL BLEU params steps (dev) (dev) ×106
base 6 512 2048 8 64 64 0.1 0.1 100K 4.92 25.8 65
(A)
1 512 512 5.29 24.9
4 128 128 5.00 25.5
16 32 32 4.91 25.8
32 16 16 5.01 25.4
(B) 16 5.16 25.1 58 32 5.01 25.4 60
(C)
2 6.11 23.7 36
4 5.19 25.3 50
8 4.88 25.5 80
256 32 32 5.75 24.5 28
1024 128 128 4.66 26.0 168
1024 5.12 25.4 53
4096 4.75 26.2 90
(D)
0.0 5.77 24.6
0.2 4.95 25.5
0.0 4.67 25.3
0.2 5.47 25.7
(E) positional embedding instead of sinusoids 4.92 25.7
big 6 1024 4096 16 0.3 300K 4.33 26.4 213
development set, newstest2013. We used beam search as described in the previous section, but no
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c1" source="https://arxiv.org/pdf/1706.03762.pdf" page="1">
based solely on attention mechanisms, dispensing with recurrence and convolutions
entirely. Experiments on two machine translation tasks show these models to
be superior in quality while being more parallelizable and requiring significantly
less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-
to-German translation task, improving over the existing best results, including
ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task,
our model establishes a new single-model state-of-the-art BLEU score of 41.8 after
training for 3.5 days on eight GPUs, a small fraction of the training costs of the
best models from the literature. We show that the Transformer generalizes well to
other tasks by applying it successfully to English constituency parsing both with
large and limited training data.
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
</chunk>
```
</details>

## r016 (g001, dev)

**Q:** How many attention heads does the Transformer use, and what is the dimension of each head?

**Reference:** h = 8 parallel attention heads, each with d_k = d_v = d_model/h = 64.

**Answer:**

The Transformer employs h = 8 parallel attention heads. For each head, the key and value dimensions are dk = dv = dmodel/h = 64, with dmodel = 512.
- The Transformer uses 8 parallel attention heads.
- Each head has dimension dk = dv = 64.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c14" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
output values. These are concatenated and once again projected, resulting in the final values, as
depicted in Figure 2.
Multi-head attention allows the model to jointly attend to information from different representation
subspaces at different positions. With a single attention head, averaging inhibits this.
MultiHead(Q, K, V ) = Concat(head1, ..., headh)W O
where headi = Attention(QW Q i , KW K i , V W V i )
Where the projections are parameter matrices W Q i ∈ Rdmodel×dk , W K i ∈ Rdmodel×dk , W V i ∈ Rdmodel×dv
and W O ∈ Rhdv ×dmodel .
In this work we employ h = 8 parallel attention layers, or heads. For each of these we use
dk = dv = dmodel/h = 64. Due to the reduced dimension of each head, the total computational cost
is similar to that of single-head attention with full dimensionality.
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c15" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
• In "encoder-decoder attention" layers, the queries come from the previous decoder layer,
and the memory keys and values come from the output of the encoder. This allows every
position in the decoder to attend over all positions in the input sequence. This mimics the
typical encoder-decoder attention mechanisms in sequence-to-sequence models such as
[38, 2, 9].
• The encoder contains self-attention layers. In a self-attention layer all of the keys, values
and queries come from the same place, in this case, the output of the previous layer in the
encoder. Each position in the encoder can attend to all positions in the previous layer of the
encoder.
• Similarly, self-attention layers in the decoder allow each position in the decoder to attend to
all positions in the decoder up to and including that position. We need to prevent leftward
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c14" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
of Transformers has become common and our im-
plementation is almost identical to the original,
we will omit an exhaustive background descrip-
tion of the model architecture and refer readers to
Vaswani et al. (2017) as well as excellent guides
such as “The Annotated Transformer.”2
In this work, we denote the number of layers
(i.e., Transformer blocks) as L, the hidden size as
H, and the number of self-attention heads as A.3
We primarily report results on two model sizes:
BERTBASE (L=12, H=768, A=12, Total Param-
eters=110M) and BERTLARGE (L=24, H=1024,
A=16, Total Parameters=340M).
BERTBASE was chosen to have the same model
size as OpenAI GPT for comparison purposes.
Critically, however, the BERT Transformer uses
bidirectional self-attention, while the GPT Trans-
former uses constrained self-attention where every
token can only attend to context to its left.4
1https://github.com/tensorﬂow/tensor2tensor
2http://nlp.seas.harvard.edu/2018/04/03/attention.html
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c9" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
Figure 1: The Transformer - model architecture.
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully
connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1,
respectively.
3.1 Encoder and Decoder Stacks
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-
wise fully connected feed-forward network. We employ a residual connection [11] around each of
the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is
LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer
itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding
layers, produce outputs of dimension dmodel = 512.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c2" source="https://arxiv.org/pdf/1706.03762.pdf" page="1">
large and limited training data.
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models and
has been crucially involved in every aspect of this work. Noam proposed scaled dot-product attention, multi-head
attention and the parameter-free position representation and became the other person involved in nearly every
detail. Niki designed, implemented, tuned and evaluated countless model variants in our original codebase and
tensor2tensor. Llion also experimented with novel model variants, was responsible for our initial codebase, and
efficient inference and visualizations. Lukasz and Aidan spent countless long days designing various parts of and
implementing tensor2tensor, replacing our earlier codebase, greatly improving results and massively accelerating
our research.
†Work performed while at Google Brain.
</chunk>
```
</details>

## r017 (g022, test)

**Q:** Which attention weight matrices does LoRA adapt in most experiments, and which choice performed best?

**Reference:** W_q and W_v; adapting both gave the best overall performance for a fixed parameter budget.

**Answer:**

LoRA is applied only to the self-attention weight matrices (Wq, Wk, Wv, Wo), with the MLP modules frozen. In the parameter-budget comparison (GPT-3, 18M trainable parameters), adapting both Wq and Wv performed best overall, outperforming adapting a single weight type with a larger rank.
- LoRA is restricted to the self-attention weight matrices (Wq, Wk, Wv, Wo); MLP modules are frozen.
- Adapting both Wq and Wv gave the best performance overall in the 18M-parameter comparison (WikiSQL 73.7, MultiNLI 91.3).
- Adapting more weight matrices at a smaller rank is preferable to adapting a single type at a larger rank.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c43" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
to maximize downstream performance? 2) Is the “optimal” adaptation matrix ∆W really rank-
deﬁcient? If so, what is a good rank to use in practice? 3) What is the connection between ∆W and
W ? Does ∆W highly correlate with W ? How large is ∆W comparing to W ?
We believe that our answers to question (2) and (3) shed light on the fundamental principles of using
pre-trained language models for downstream tasks, which is a critical topic in NLP.
7.1 WHICH WEIGHT MATRICES IN TRANSFORMER SHOULD WE APPLY LORA TO?
Given a limited parameter budget, which types of weights should we adapt with LoRA to obtain
the best performance on downstream tasks? As mentioned in Section 4.2, we only consider weight
matrices in the self-attention module. We set a parameter budget of 18M (roughly 35MB if stored
in FP16) on GPT-3 175B, which corresponds to r = 8 if we adapt one type of attention weights or
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c19" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
guarantees that we do not introduce any additional latency during inference compared to a ﬁne-tuned
model by construction.
4.2 APPLYING LORA TO TRANSFORMER
In principle, we can apply LoRA to any subset of weight matrices in a neural network to reduce the
number of trainable parameters. In the Transformer architecture, there are four weight matrices in
the self-attention module (Wq,Wk,Wv,Wo) and two in the MLP module. We treat Wq (or Wk, Wv)
as a single matrix of dimension dmodel×dmodel, even though the output dimension is usually sliced
into attention heads. We limit our study to only adapting the attention weights for downstream
tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity
and parameter-efﬁciency.We further study the effect on adapting different types of attention weight
matrices in a Transformer in Section 7.1. We leave the empirical investigation of adapting the MLP
layers, LayerNorm layers, and biases to a future work.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c5" source="https://arxiv.org/pdf/2106.09685.pdf" page="2">
adaptation instead, while keeping the pre-trained weights frozen, as shown in Figure 1. Using GPT-3
175B as an example, we show that a very low rank (i.e., r in Figure 1 can be one or two) sufﬁces even
when the full rank (i.e., d) is as high as 12,288, making LoRA both storage- and compute-efﬁcient.
LoRA possesses several key advantages.
• A pre-trained model can be shared and used to build many small LoRA modules for dif-
ferent tasks. We can freeze the shared model and efﬁciently switch tasks by replacing the
matrices A and B in Figure 1, reducing the storage requirement and task-switching over-
head signiﬁcantly.
• LoRA makes training more efﬁcient and lowers the hardware barrier to entry by up to 3
times when using adaptive optimizers since we do not need to calculate the gradients or
maintain the optimizer states for most parameters. Instead, we only optimize the injected,
much smaller low-rank matrices.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c46" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
Table 6 shows that, surprisingly, LoRA already performs competitively with a very small r (more
so for {Wq,Wv} than just Wq). This suggests the update matrix ∆W could have a very small
“intrinsic rank”.6 To further support this ﬁnding, we check the overlap of the subspaces learned by
different choices of r and by different random seeds. We argue that increasing r does not cover a
more meaningful subspace, which suggests that a low-rank adaptation matrix is sufﬁcient.
6However, we do not expect a small r to work for every task or dataset. Consider the following thought
experiment: if the downstream task were in a different language than the one used for pre-training, retraining
the entire model (similar to LoRA with r = dmodel) could certainly outperform LoRA with a small r.
10
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c44" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
# of Trainable Parameters = 18M
Weight Type Wq Wk Wv Wo Wq,Wk Wq,Wv Wq,Wk,Wv,Wo
Rank r 8 8 8 8 4 4 2
WikiSQL (±0.5%) 70.4 70.0 73.0 73.2 71.4 73.7 73.7
MultiNLI (±0.1%) 91.0 90.8 91.0 91.3 91.3 91.3 91.7
Table 5: Validation accuracy on WikiSQL and MultiNLI after applying LoRA to different types of
attention weights in GPT-3, given the same number of trainable parameters. Adapting both Wq and
Wv gives the best performance overall. We ﬁnd the standard deviation across random seeds to be
consistent for a given dataset, which we report in the ﬁrst column.
Note that putting all the parameters in ∆Wq or ∆Wk results in signiﬁcantly lower performance,
while adapting both Wq and Wv yields the best result. This suggests that even a rank of four
captures enough information in ∆W such that it is preferable to adapt more weight matrices than
adapting a single type of weights with a larger rank.
</chunk>
```
</details>

## r018 (g011, dev)

**Q:** What GLUE score and SQuAD v1.1 Test F1 does BERT report?

**Reference:** GLUE score 80.5% (7.7 point absolute improvement) and SQuAD v1.1 Test F1 93.2.

**Answer:**

BERT reports a GLUE score of 80.5 and a SQuAD v1.1 Test F1 of 93.2. The GLUE score of 80.5 corresponds to BERTLARGE on the official GLUE leaderboard, and the SQuAD v1.1 Test F1 of 93.2 is the result for BERTLARGE (Ensemble + TriviaQA) reported in the results table.
- BERT reports a GLUE score of 80.5%.
- BERT reports a SQuAD v1.1 Test F1 of 93.2.
- On the official GLUE leaderboard, BERTLARGE obtains a score of 80.5.
- In the SQuAD 1.1 results table, BERTLARGE (Ens.+TriviaQA) achieves a Test F1 of 93.2.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c29" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
GLUE leaderboard10, BERTLARGE obtains a score
of 80.5, compared to OpenAI GPT, which obtains
72.8 as of the date of writing.
We ﬁnd that BERTLARGE signiﬁcantly outper-
forms BERTBASE across all tasks, especially those
with very little training data. The effect of model
size is explored more thoroughly in Section 5.2.
4.2 SQuAD v1.1
The Stanford Question Answering Dataset
(SQuAD v1.1) is a collection of 100k crowd-
sourced question/answer pairs (Rajpurkar et al.,
2016). Given a question and a passage from
9The GLUE data set distribution does not include the Test
labels, and we only made a single GLUE evaluation server
submission for each of BERTBASE and BERTLARGE.
10https://gluebenchmark.com/leaderboard
Wikipedia containing the answer, the task is to
predict the answer text span in the passage.
As shown in Figure 1, in the question answer-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c32" source="https://arxiv.org/pdf/1810.04805.pdf" page="7">
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human - - 82.3 91.2
#1 Ensemble - nlnet - - 86.0 91.7
#2 Ensemble - QANet - - 84.5 90.5
Published
BiDAF+ELMo (Single) - 85.6 - 85.8
R.M. Reader (Ensemble) 81.2 87.9 82.3 88.5
Ours
BERTBASE (Single) 80.8 88.5 - -
BERTLARGE (Single) 84.1 90.9 - -
BERTLARGE (Ensemble) 85.8 91.8 - -
BERTLARGE (Sgl.+TriviaQA) 84.2 91.1 85.1 91.8
BERTLARGE (Ens.+TriviaQA) 86.2 92.2 87.4 93.2
Table 2: SQuAD 1.1 results. The BERT ensemble
is 7x systems which use different pre-training check-
points and ﬁne-tuning seeds.
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human 86.3 89.0 86.9 89.5
#1 Single - MIR-MRC (F-Net) - - 74.8 78.0
#2 Single - nlnet - - 74.2 77.1
Published
unet (Ensemble) - - 71.4 74.9
SLQA+ (Single) - 71.4 74.4
Ours
BERTLARGE (Single) 78.7 81.9 80.0 83.1
Table 3: SQuAD 2.0 results. We exclude entries that
use BERT as one of their components.
tuning data, we only lose 0.1-0.4 F1, still outper-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c33" source="https://arxiv.org/pdf/1810.04805.pdf" page="7">
Table 3: SQuAD 2.0 results. We exclude entries that
use BERT as one of their components.
tuning data, we only lose 0.1-0.4 F1, still outper-
forming all existing systems by a wide margin.12
4.3 SQuAD v2.0
The SQuAD 2.0 task extends the SQuAD 1.1
problem deﬁnition by allowing for the possibility
that no short answer exists in the provided para-
graph, making the problem more realistic.
We use a simple approach to extend the SQuAD
v1.1 BERT model for this task. We treat ques-
tions that do not have an answer as having an an-
swer span with start and end at the [CLS] to-
ken. The probability space for the start and end
answer span positions is extended to include the
position of the [CLS] token. For prediction, we
compare the score of the no-answer span: snull =
S·C + E·C to the score of the best non-null span
12The TriviaQA data we used consists of paragraphs from
TriviaQA-Wiki formed of the ﬁrst 400 tokens in documents,
that contain at least one of the provided possible answers.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c1" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
sults on eleven natural language processing
tasks, including pushing the GLUE score to
80.5% (7.7% point absolute improvement),
MultiNLI accuracy to 86.7% (4.6% absolute
improvement), SQuAD v1.1 question answer-
ing Test F1 to 93.2 (1.5 point absolute im-
provement) and SQuAD v2.0 Test F1 to 83.1
(5.1 point absolute improvement).
1 Introduction
Language model pre-training has been shown to
be effective for improving many natural language
processing tasks (Dai and Le, 2015; Peters et al.,
2018a; Radford et al., 2018; Howard and Ruder,
2018). These include sentence-level tasks such as
natural language inference (Bowman et al., 2015;
Williams et al., 2018) and paraphrasing (Dolan
and Brockett, 2005), which aim to predict the re-
lationships between sentences by analyzing them
holistically, as well as token-level tasks such as
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c28" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
We use a batch size of 32 and ﬁne-tune for 3
epochs over the data for all GLUE tasks. For each
task, we selected the best ﬁne-tuning learning rate
(among 5e-5, 4e-5, 3e-5, and 2e-5) on the Dev set.
Additionally, for BERTLARGE we found that ﬁne-
tuning was sometimes unstable on small datasets,
so we ran several random restarts and selected the
best model on the Dev set. With random restarts,
we use the same pre-trained checkpoint but per-
form different ﬁne-tuning data shufﬂing and clas-
siﬁer layer initialization.9
Results are presented in Table 1. Both
BERTBASE and BERTLARGE outperform all sys-
tems on all tasks by a substantial margin, obtaining
4.5% and 7.0% respective average accuracy im-
provement over the prior state of the art. Note that
BERTBASE and OpenAI GPT are nearly identical
in terms of model architecture apart from the at-
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
</chunk>
```
</details>

## r019 (g004, test)

**Q:** Why did the Transformer authors choose sinusoidal positional encodings over learned positional embeddings?

**Reference:** Both gave nearly identical results; sinusoids were chosen because they may let the model extrapolate to sequences longer than those seen in training.

**Answer:**

The authors chose sinusoidal positional encodings over learned positional embeddings for two stated reasons, though they note the two versions produced nearly identical empirical results. First, they hypothesized that the sinusoidal form would allow the model to easily learn to attend by relative positions, because for any fixed offset k, PE(pos+k) can be represented as a linear function of PE(pos). Second, they chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than those encountered during training. They had experimented with learned positional embeddings and found the two versions produced nearly identical results (see Table 3 row (E)).
- The authors chose sinusoidal encodings because they hypothesized it would help the model learn to attend by relative positions (PE(pos+k) is a linear function of PE(pos)), and their experiments showed learned positional embeddings produced nearly identical results.
- The sinusoidal version was chosen because it may allow the model to extrapolate to sequence lengths longer than those seen during training.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c19" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
as the embeddings, so that the two can be summed. There are many choices of positional encodings,
learned and fixed [9].
In this work, we use sine and cosine functions of different frequencies:
P E(pos,2i) = sin(pos/100002i/dmodel )
P E(pos,2i+1) = cos(pos/100002i/dmodel )
where pos is the position and i is the dimension. That is, each dimension of the positional encoding
corresponds to a sinusoid. The wavelengths form a geometric progression from 2π to 10000 · 2π. We
chose this function because we hypothesized it would allow the model to easily learn to attend by
relative positions, since for any fixed offset k, P Epos+k can be represented as a linear function of
P Epos.
We also experimented with using learned positional embeddings [9] instead, and found that the two
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c32" source="https://arxiv.org/pdf/1706.03762.pdf" page="9">
sinusoidal positional encoding with learned positional embeddings [9], and observe nearly identical
results to the base model.
6.3 English Constituency Parsing
To evaluate if the Transformer can generalize to other tasks we performed experiments on English
constituency parsing. This task presents specific challenges: the output is subject to strong structural
constraints and is significantly longer than the input. Furthermore, RNN sequence-to-sequence
models have not been able to attain state-of-the-art results in small-data regimes [37].
We trained a 4-layer transformer with dmodel = 1024 on the Wall Street Journal (WSJ) portion of the
Penn Treebank [25], about 40K training sentences. We also trained it in a semi-supervised setting,
using the larger high-confidence and BerkleyParser corpora from with approximately 17M sentences
[37]. We used a vocabulary of 16K tokens for the WSJ only setting and a vocabulary of 32K tokens
for the semi-supervised setting.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c2" source="https://arxiv.org/pdf/1706.03762.pdf" page="1">
large and limited training data.
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models and
has been crucially involved in every aspect of this work. Noam proposed scaled dot-product attention, multi-head
attention and the parameter-free position representation and became the other person involved in nearly every
detail. Niki designed, implemented, tuned and evaluated countless model variants in our original codebase and
tensor2tensor. Llion also experimented with novel model variants, was responsible for our initial codebase, and
efficient inference and visualizations. Lukasz and Aidan spent countless long days designing various parts of and
implementing tensor2tensor, replacing our earlier codebase, greatly improving results and massively accelerating
our research.
†Work performed while at Google Brain.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c6" source="https://arxiv.org/pdf/1706.03762.pdf" page="2">
The Transformer allows for significantly more parallelization and can reach a new state of the art in
translation quality after being trained for as little as twelve hours on eight P100 GPUs.
2 Background
The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU
[16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building
block, computing hidden representations in parallel for all input and output positions. In these models,
the number of operations required to relate signals from two arbitrary input or output positions grows
in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes
it more difficult to learn dependencies between distant positions [12]. In the Transformer this is
reduced to a constant number of operations, albeit at the cost of reduced effective resolution due
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c20" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
because it may allow the model to extrapolate to sequence lengths longer than the ones encountered
during training.
4 Why Self-Attention
In this section we compare various aspects of self-attention layers to the recurrent and convolu-
tional layers commonly used for mapping one variable-length sequence of symbol representations
(x1, ..., xn) to another sequence of equal length (z1, ..., zn), with xi, zi ∈ Rd, such as a hidden
layer in a typical sequence transduction encoder or decoder. Motivating our use of self-attention we
consider three desiderata.
One is the total computational complexity per layer. Another is the amount of computation that can
be parallelized, as measured by the minimum number of sequential operations required.
The third is the path length between long-range dependencies in the network. Learning long-range
</chunk>
```
</details>

## r020 (g023, dev)

**Q:** How much does LoRA reduce VRAM and checkpoint size for GPT-3 175B?

**Reference:** Training VRAM from 1.2TB to 350GB, and checkpoint size from 350GB to 35MB (r = 4, query and value only).

**Answer:**

For GPT-3 175B, LoRA reduces training VRAM from 1.2TB to 350GB (a reduction of up to 2/3, since optimizer states for frozen parameters are not stored). The checkpoint size is reduced by roughly 10,000×, from 350GB to 35MB, when r = 4 and only the query and value projection matrices are adapted.
- LoRA reduces GPT-3 175B training VRAM from 1.2TB to 350GB, up to a 2/3 reduction.
- LoRA reduces the GPT-3 175B checkpoint size by roughly 10,000×, from 350GB to 35MB, with r=4 and only query/value projection matrices adapted.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c20" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
layers, LayerNorm layers, and biases to a future work.
Practical Beneﬁts and Limitations. The most signiﬁcant beneﬁt comes from the reduction in
memory and storage usage. For a large Transformer trained with Adam, we reduce that VRAM
usage by up to 2/3 if r ≪ dmodel as we do not need to store the optimizer states for the frozen
parameters. On GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to
350GB. With r = 4 and only the query and value projection matrices being adapted, the checkpoint
size is reduced by roughly 10,000× (from 350GB to 35MB)4. This allows us to train with signiﬁ-
cantly fewer GPUs and avoid I/O bottlenecks. Another beneﬁt is that we can switch between tasks
while deployed at a much lower cost by only swapping the LoRA weights as opposed to all the
parameters. This allows for the creation of many customized models that can be swapped in and out
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c21" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
during training on GPT-3 175B compared to full ﬁne-tuning5 as we do not need to calculate the
gradient for the vast majority of the parameters.
LoRA also has its limitations. For example, it is not straightforward to batch inputs to different tasks
with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate
additional inference latency. Though it is possible to not merge the weights and dynamically choose
the LoRA modules to use for samples in a batch for scenarios where latency is not critical.
5 EMPIRICAL EXPERIMENTS
We evaluate the downstream task performance of LoRA on RoBERTa (Liu et al., 2019), De-
BERTa (He et al., 2021), and GPT-2 (Radford et al., b), before scaling up to GPT-3 175B (Brown
et al., 2020). Our experiments cover a wide range of tasks, from natural language understanding
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c82" source="https://arxiv.org/pdf/2106.09685.pdf" page="19">
in Li & Liang (2021). Accordingly, we also tune the above hyperparameters for LoRA. We report the
mean over 3 random seeds; the result for each run is taken from the best epoch. The hyperparameters
used for LoRA in GPT-2 are listed in Table 11. For those used for other baselines, see Li & Liang
(2021).
D.4 GPT-3
For all GPT-3 experiments, we train using AdamW (Loshchilov & Hutter, 2017) for 2 epochs with
a batch size of 128 samples and a weight decay factor of 0.1. We use a sequence length of 384 for
19
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c34" source="https://arxiv.org/pdf/2106.09685.pdf" page="8">
5.5 SCALING UP TO GPT-3 175B
As a ﬁnal stress test for LoRA, we scale up to GPT-3 with 175 billion parameters. Due to the high
training cost, we only report the typical standard deviation for a given task over random seeds, as
opposed to providing one for every entry. See Section D.4 for details on the hyperparameters used.
As shown in Table 4, LoRA matches or exceeds the ﬁne-tuning baseline on all three datasets. Note
that not all methods beneﬁt monotonically from having more trainable parameters, as shown in Fig-
ure 2. We observe a signiﬁcant performance drop when we use more than 256 special tokens for
preﬁx-embedding tuning or more than 32 special tokens for preﬁx-layer tuning. This corroborates
similar observations in Li & Liang (2021). While a thorough investigation into this phenomenon
is out-of-scope for this work, we suspect that having more special tokens causes the input distri-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c79" source="https://arxiv.org/pdf/2106.09685.pdf" page="18">
we tune learning rate, dropout probability, warm-up steps, and batch size. We use the same model
sequence length used by (He et al., 2021) to keep our comparison fair. Following He et al. (2021),
we initialize the LoRA modules to our best MNLI checkpoint when adapting to MRPC, RTE, and
STS-B, instead of the usual initialization; the pre-trained model stays frozen for all tasks. We report
the median over 5 random seeds; the result for each run is taken from the best epoch. See the
hyperparameters used in our runs in Table 10.
18
</chunk>
```
</details>

## r021 (g010, test)

**Q:** What hardware was used to pre-train BERT and how long did it take?

**Reference:** BERT-base on 4 Cloud TPUs (16 chips), BERT-large on 16 Cloud TPUs (64 chips); each pre-training took 4 days.

**Answer:**

BERT was pre-trained on Cloud TPUs. BERTBASE used 4 Cloud TPUs in a Pod configuration (16 TPU chips total), and BERTLARGE used 16 Cloud TPUs (64 TPU chips total). Each pre-training run took 4 days to complete.
- BERTBASE was trained on 4 Cloud TPUs in Pod configuration (16 TPU chips total) and BERTLARGE on 16 Cloud TPUs (64 TPU chips total); each pre-training took 4 days.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c68" source="https://arxiv.org/pdf/1810.04805.pdf" page="13">
training loss is the sum of the mean masked LM
likelihood and the mean next sentence prediction
likelihood.
Training of BERTBASE was performed on 4
Cloud TPUs in Pod conﬁguration (16 TPU chips
total).13 Training of BERTLARGE was performed
on 16 Cloud TPUs (64 TPU chips total). Each pre-
training took 4 days to complete.
Longer sequences are disproportionately expen-
sive because attention is quadratic to the sequence
length. To speed up pretraing in our experiments,
we pre-train the model with sequence length of
128 for 90% of the steps. Then, we train the rest
10% of the steps of sequence of 512 to learn the
positional embeddings.
A.3 Fine-tuning Procedure
For ﬁne-tuning, most model hyperparameters are
the same as in pre-training, with the exception of
the batch size, learning rate, and number of train-
ing epochs. The dropout probability was always
kept at 0.1. The optimal hyperparameter values
are task-speciﬁc, but we found the following range
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c11" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
BERT BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Question Paragraph
Start/End Span
BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Masked Sentence A Masked Sentence B
Pre-training Fine-Tuning
NSP Mask LM Mask LM
Unlabeled Sentence A and B Pair 
SQuAD
Question Answer Pair
NERMNLI
Figure 1: Overall pre-training and ﬁne-tuning procedures for BERT. Apart from output layers, the same architec-
tures are used in both pre-training and ﬁne-tuning. The same pre-trained model parameters are used to initialize
models for different down-stream tasks. During ﬁne-tuning, all parameters are ﬁne-tuned. [CLS] is a special
symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating ques-
tions/answers).
ing and auto-encoder objectives have been used
for pre-training such models (Howard and Ruder,
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c72" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
• GPT used the same learning rate of 5e-5 for
all ﬁne-tuning experiments; BERT chooses a
task-speciﬁc ﬁne-tuning learning rate which
performs the best on the development set.
To isolate the effect of these differences, we per-
form ablation experiments in Section 5.1 which
demonstrate that the majority of the improvements
are in fact coming from the two pre-training tasks
and the bidirectionality they enable.
A.5 Illustrations of Fine-tuning on Different
Tasks
The illustration of ﬁne-tuning BERT on different
tasks can be seen in Figure 4. Our task-speciﬁc
models are formed by incorporating BERT with
one additional output layer, so a minimal num-
ber of parameters need to be learned from scratch.
Among the tasks, (a) and (b) are sequence-level
tasks while (c) and (d) are token-level tasks. In
the ﬁgure, E represents the input embedding, Ti
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c62" source="https://arxiv.org/pdf/1810.04805.pdf" page="12">
dinov, Raquel Urtasun, Antonio Torralba, and Sanja
Fidler. 2015. Aligning books and movies: Towards
story-like visual explanations by watching movies
and reading books. In Proceedings of the IEEE
international conference on computer vision, pages
19–27.
Appendix for “BERT: Pre-training of
Deep Bidirectional Transformers for
Language Understanding”
We organize the appendix into three sections:
• Additional implementation details for BERT
are presented in Appendix A;
• Additional details for our experiments are
presented in Appendix B; and
• Additional ablation studies are presented in
Appendix C.
We present additional ablation studies for
BERT including:
– Effect of Number of Training Steps; and
– Ablation for Different Masking Proce-
dures.
A Additional Details for BERT
A.1 Illustration of the Pre-training Tasks
We provide examples of the pre-training tasks in
the following.
Masked LM and the Masking Procedure As-
suming the unlabeled sentence is my dog is
</chunk>
```
</details>

## r022 (g007, test)

**Q:** What corpora was BERT pre-trained on?

**Reference:** BooksCorpus (800M words) and English Wikipedia (2,500M words, text passages only).

**Answer:**

According to the BERT paper, the model was pre-trained on the BooksCorpus (800M words) and Wikipedia (2,500M words).
- BERT was pre-trained on the BooksCorpus (800M words) and Wikipedia (2,500M words).

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c0" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
BERT: Pre-training of Deep Bidirectional Transformers for
Language Understanding
Jacob Devlin Ming-Wei Chang Kenton Lee Kristina Toutanova
Google AI Language
{jacobdevlin,mingweichang,kentonl,kristout}@google.com
Abstract
We introduce a new language representa-
tion model called BERT, which stands for
Bidirectional Encoder Representations from
Transformers. Unlike recent language repre-
sentation models (Peters et al., 2018a; Rad-
ford et al., 2018), BERT is designed to pre-
train deep bidirectional representations from
unlabeled text by jointly conditioning on both
left and right context in all layers. As a re-
sult, the pre-trained BERT model can be ﬁne-
tuned with just one additional output layer
to create state-of-the-art models for a wide
range of tasks, such as question answering and
language inference, without substantial task-
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c11" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
BERT BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Question Paragraph
Start/End Span
BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Masked Sentence A Masked Sentence B
Pre-training Fine-Tuning
NSP Mask LM Mask LM
Unlabeled Sentence A and B Pair 
SQuAD
Question Answer Pair
NERMNLI
Figure 1: Overall pre-training and ﬁne-tuning procedures for BERT. Apart from output layers, the same architec-
tures are used in both pre-training and ﬁne-tuning. The same pre-trained model parameters are used to initialize
models for different down-stream tasks. During ﬁne-tuning, all parameters are ﬁne-tuned. [CLS] is a special
symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating ques-
tions/answers).
ing and auto-encoder objectives have been used
for pre-training such models (Howard and Ruder,
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c17" source="https://arxiv.org/pdf/1810.04805.pdf" page="4">
single sequence. We differentiate the sentences in
two ways. First, we separate them with a special
token ([SEP]). Second, we add a learned embed-
ding to every token indicating whether it belongs
to sentence A or sentence B. As shown in Figure 1,
we denote input embedding as E, the ﬁnal hidden
vector of the special [CLS] token as C ∈ RH ,
and the ﬁnal hidden vector for the ith input token
as Ti ∈ RH .
For a given token, its input representation is
constructed by summing the corresponding token,
segment, and position embeddings. A visualiza-
tion of this construction can be seen in Figure 2.
3.1 Pre-training BERT
Unlike Peters et al. (2018a) and Radford et al.
(2018), we do not use traditional left-to-right or
right-to-left language models to pre-train BERT.
Instead, we pre-train BERT using two unsuper-
vised tasks, described in this section. This step
is presented in the left part of Figure 1.
Task #1: Masked LM Intuitively, it is reason-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c6" source="https://arxiv.org/pdf/1810.04805.pdf" page="2">
• We show that pre-trained representations reduce
the need for many heavily-engineered task-
speciﬁc architectures. BERT is the ﬁrst ﬁne-
tuning based representation model that achieves
state-of-the-art performance on a large suite
of sentence-level and token-level tasks, outper-
forming many task-speciﬁc architectures.
• BERT advances the state of the art for eleven
NLP tasks. The code and pre-trained mod-
els are available at https://github.com/
google-research/bert.
2 Related Work
There is a long history of pre-training general lan-
guage representations, and we brieﬂy review the
most widely-used approaches in this section.
2.1 Unsupervised Feature-based Approaches
Learning widely applicable representations of
words has been an active area of research for
decades, including non-neural (Brown et al., 1992;
Ando and Zhang, 2005; Blitzer et al., 2006) and
neural (Mikolov et al., 2013; Pennington et al.,
2014) methods. Pre-trained word embeddings
</chunk>
```
</details>

## r023 (g014, dev)

**Q:** Which retriever and generator does RAG use?

**Reference:** A DPR bi-encoder retriever (BERT-base document and query encoders) and a BART-large seq2seq generator.

**Answer:**

RAG combines a dense retriever (DPR, a BERT-based bi-encoder) with a BART seq2seq generator. The retriever pη(z|x) returns a top-K distribution over text passages given a query x, and the BART generator pθ(y|x,z) conditions on the retrieved documents plus the input to produce the output. The retriever is initialized from a pre-trained DPR bi-encoder (BERTBASE encoders for query and document) and, together with the BART generator, is jointly fine-tuned on the target task.
- RAG uses DPR as the retriever and BART as the seq2seq generator.
- RAG's two components are a retriever that returns a top-K distribution over passages and a generator that conditions on the retrieved documents.
- The retriever is a BERT-based (BERTBASE) bi-encoder from DPR, initialized from a pre-trained bi-encoder used to build the document index.
- Both the generator and retriever are jointly learned during fine-tuning.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c34" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
[33, 59, 39], we also investigate generation diversity by calculating the ratio of distinct ngrams to
total ngrams generated by different models. Table 5 shows that RAG-Sequence’s generations are
more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing
any diversity-promoting decoding.
Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.
To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever
during training. As shown in Table 6, learned retrieval improves results for all tasks.
We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace
RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c24" source="https://arxiv.org/pdf/2005.11401.pdf" page="5">
4 Results
4.1 Open-domain Question Answering
Table 1 shows results for RAG along with state-of-the-art models. On all four open-domain QA
tasks, RAG sets a new state of the art (only on the T5-comparable split for TQA). RAG combines
the generation ﬂexibility of the “closed-book” (parametric only) approaches and the performance of
"open-book" retrieval-based approaches. Unlike REALM and T5+SSM, RAG enjoys strong results
without expensive, specialized “salient span masking” pre-training [20]. It is worth noting that RAG’s
retriever is initialized using DPR’s retriever, which uses retrieval supervision on Natural Questions
and TriviaQA. RAG compares favourably to the DPR QA system, which uses a BERT-based “cross-
encoder” to re-rank documents, along with an extractive reader. RAG demonstrates that neither a
re-ranker nor extractive reader is necessary for state-of-the-art performance.
There are several advantages to generating answers even when it is possible to extract them. Docu-
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c6" source="https://arxiv.org/pdf/2005.11401.pdf" page="2">
retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on
the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with
the input to generate the output. We marginalize the latent documents with a top-K approximation,
either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token
basis (where different documents are responsible for different tokens). Like T5 [51] or BART, RAG
can be ﬁne-tuned on any seq2seq task, whereby both the generator and retriever are jointly learned.
There has been extensive previous work proposing architectures to enrich systems with non-parametric
memory which are trained from scratch for speciﬁc tasks, e.g. memory networks [64, 55], stack-
augmented networks [25] and memory layers [30]. In contrast, we explore a setting where both
parametric and non-parametric memory components are pre-trained and pre-loaded with extensive
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c8" source="https://arxiv.org/pdf/2005.11401.pdf" page="2">
generation, and we ﬁnd that our models generate responses that are more factual, speciﬁc, and
diverse than a BART baseline. For FEVER [56] fact veriﬁcation, we achieve results within 4.3% of
state-of-the-art pipeline models which use strong retrieval supervision. Finally, we demonstrate that
the non-parametric memory can be replaced to update the models’ knowledge as the world changes.1
2 Methods
We explore RAG models, which use the input sequence x to retrieve text documents z and use them
as additional context when generating the target sequence y. As shown in Figure 1, our models
leverage two components: (i) a retriever pη(z|x) with parameters η that returns (top-K truncated)
distributions over text passages given a query x and (ii) a generator pθ(yi|x,z,y1:i−1) parametrized
1Code to run experiments with RAG has been open-sourced as part of the HuggingFace Transform-
ers Library [66] and can be found at https://github.com/huggingface/transformers/blob/master/
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c12" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
pRAG-Token(y|x) ≈
N∏
i
∑
z∈top-k(p(·|x))
pη(z|x)pθ(yi|x,z,y1:i−1)
Finally, we note that RAG can be used for sequence classiﬁcation tasks by considering the target class
as a target sequence of length one, in which case RAG-Sequence and RAG-Token are equivalent.
2.2 Retriever: DPR
The retrieval component pη(z|x) is based on DPR [26]. DPR follows a bi-encoder architecture:
pη(z|x) ∝ exp
(
d(z)⊤q(x) ) d(z) = BERTd(z), q(x) = BERTq(x)
where d(z) is a dense representation of a document produced by a BERTBASE document encoder [8],
and q(x) a query representation produced by a query encoder, also based on BERTBASE. Calculating
top-k(pη(·|x)), the list of k documents z with highest prior probability pη(z|x), is a Maximum Inner
Product Search (MIPS) problem, which can be approximately solved in sub-linear time [23]. We use
a pre-trained bi-encoder from DPR to initialize our retriever and to build the document index. This
</chunk>
```
</details>

## r024 (g019, dev)

**Q:** By how much does LoRA reduce trainable parameters and GPU memory compared to fine-tuning GPT-3 175B?

**Reference:** Trainable parameters by 10,000 times and GPU memory by 3 times.

**Answer:**

Compared to GPT-3 175B fine-tuned with Adam, LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times.
- LoRA reduces trainable parameters by 10,000x and GPU memory by 3x vs GPT-3 175B fine-tuning.
- The ~3x hardware/memory benefit comes from not computing gradients or optimizer states for most parameters.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c1" source="https://arxiv.org/pdf/2106.09685.pdf" page="1">
layer of the Transformer architecture, greatly reducing the number of trainable pa-
rameters for downstream tasks. Compared to GPT-3 175B ﬁne-tuned with Adam,
LoRA can reduce the number of trainable parameters by 10,000 times and the
GPU memory requirement by 3 times. LoRA performs on-par or better than ﬁne-
tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite hav-
ing fewer trainable parameters, a higher training throughput, and, unlike adapters,
no additional inference latency. We also provide an empirical investigation into
rank-deﬁciency in language model adaptation, which sheds light on the efﬁcacy of
LoRA. We release a package that facilitates the integration of LoRA with PyTorch
models and provide our implementations and model checkpoints for RoBERTa,
DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.
1 INTRODUCTION
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
h
𝐵 = 0
𝐴 = 𝒩(0, 𝜎2)
𝑑
𝑟
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
f(x)
𝑑
Figure 1: Our reparametriza-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c21" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
during training on GPT-3 175B compared to full ﬁne-tuning5 as we do not need to calculate the
gradient for the vast majority of the parameters.
LoRA also has its limitations. For example, it is not straightforward to batch inputs to different tasks
with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate
additional inference latency. Though it is possible to not merge the weights and dynamically choose
the LoRA modules to use for samples in a batch for scenarios where latency is not critical.
5 EMPIRICAL EXPERIMENTS
We evaluate the downstream task performance of LoRA on RoBERTa (Liu et al., 2019), De-
BERTa (He et al., 2021), and GPT-2 (Radford et al., b), before scaling up to GPT-3 175B (Brown
et al., 2020). Our experiments cover a wide range of tasks, from natural language understanding
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c34" source="https://arxiv.org/pdf/2106.09685.pdf" page="8">
5.5 SCALING UP TO GPT-3 175B
As a ﬁnal stress test for LoRA, we scale up to GPT-3 with 175 billion parameters. Due to the high
training cost, we only report the typical standard deviation for a given task over random seeds, as
opposed to providing one for every entry. See Section D.4 for details on the hyperparameters used.
As shown in Table 4, LoRA matches or exceeds the ﬁne-tuning baseline on all three datasets. Note
that not all methods beneﬁt monotonically from having more trainable parameters, as shown in Fig-
ure 2. We observe a signiﬁcant performance drop when we use more than 256 special tokens for
preﬁx-embedding tuning or more than 32 special tokens for preﬁx-layer tuning. This corroborates
similar observations in Li & Liang (2021). While a thorough investigation into this phenomenon
is out-of-scope for this work, we suspect that having more special tokens causes the input distri-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c86" source="https://arxiv.org/pdf/2106.09685.pdf" page="21">
Hyperparameters Fine-Tune PreEmbed PreLayer BitFit AdapterH LoRA
Optimizer AdamW
Batch Size 128
# Epoch 2
Warmup Tokens 250,000
LR Schedule Linear
Learning Rate 5.00E-06 5.00E-04 1.00E-04 1.6E-03 1.00E-04 2.00E-04
Table 12: The training hyperparameters used for different GPT-3 adaption methods. We use the
same hyperparameters for all datasets after tuning learning rate.
rally, we replace them after every Transformer block with an input agnostic vector. Thus, both the
embeddings and subsequent Transformer block activations are treated as trainable parameters. For
more on preﬁx-layer tuning, see Section 5.1.
In Table 15, we show the evaluation results of LoRA+PE and LoRA+PL on WikiSQL and MultiNLI.
First of all, LoRA+PE signiﬁcantly outperforms both LoRA and preﬁx-embedding tuning on
WikiSQL, which indicates that LoRA is somewhat orthogonal to preﬁx-embedding tuning. On
MultiNLI, the combination of LoRA+PE doesn’t perform better than LoRA, possibly because LoRA
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c5" source="https://arxiv.org/pdf/2106.09685.pdf" page="2">
adaptation instead, while keeping the pre-trained weights frozen, as shown in Figure 1. Using GPT-3
175B as an example, we show that a very low rank (i.e., r in Figure 1 can be one or two) sufﬁces even
when the full rank (i.e., d) is as high as 12,288, making LoRA both storage- and compute-efﬁcient.
LoRA possesses several key advantages.
• A pre-trained model can be shared and used to build many small LoRA modules for dif-
ferent tasks. We can freeze the shared model and efﬁciently switch tasks by replacing the
matrices A and B in Figure 1, reducing the storage requirement and task-switching over-
head signiﬁcantly.
• LoRA makes training more efﬁcient and lowers the hardware barrier to entry by up to 3
times when using adaptive optimizers since we do not need to calculate the gradients or
maintain the optimizer states for most parameters. Instead, we only optimize the injected,
much smaller low-rank matrices.
</chunk>
```
</details>

## r025 (g013, test)

**Q:** What is the difference between RAG-Sequence and RAG-Token?

**Reference:** RAG-Sequence uses the same retrieved document to generate the whole output; RAG-Token can use a different document for each target token.

**Answer:**

RAG-Sequence and RAG-Token are two variants of the RAG model that marginalize over retrieved documents differently. RAG-Sequence uses the same retrieved document to generate the entire output sequence, treating the document as a single latent variable. RAG-Token, by contrast, can use a different document to generate each individual token. Because of this difference, RAG-Sequence decoding requires a "Thorough Decoding" procedure that runs beam search per document, while RAG-Token's likelihood factors into a per-token likelihood amenable to standard beam search. The two also show different performance characteristics: on Jeopardy question generation RAG-Token outperforms RAG-Sequence, while RAG-Sequence's generations are more diverse than RAG-Token's, and on NQ RAG-Sequence improves monotonically with more retrieved documents whereas RAG-Token peaks at 10.
- The core difference is how they marginalize over retrieved documents: RAG-Sequence uses the same document to predict every target token, while RAG-Token can use a different document for each token.
- RAG-Sequence treats the retrieved document as a single latent variable and uses it to generate the complete sequence.
- Because RAG-Sequence's likelihood does not factor into a conventional per-token likelihood, it cannot be solved with a single beam search and instead requires running beam search for each document ("Thorough Decoding").
- On Jeopardy question generation, RAG-Token outperforms RAG-Sequence, likely because it can combine content from several documents.
- RAG-Sequence produces more diverse generations than RAG-Token.
- In open-domain QA, RAG-Sequence improves monotonically with more retrieved documents, while RAG-Token peaks at 10 retrieved documents.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c28" source="https://arxiv.org/pdf/2005.11401.pdf" page="6">
BART generations (see §4.5).
4.3 Jeopardy Question Generation
Table 2 shows that RAG-Token performs better than RAG-Sequence on Jeopardy question generation,
with both models outperforming BART on Q-BLEU-1. 4 shows human evaluation results, over 452
pairs of generations from BART and RAG-Token. Evaluators indicated that BART was more factual
than RAG in only 7.1% of cases, while RAG was more factual in 42.7% of cases, and both RAG and
BART were factual in a further 17% of cases, clearly demonstrating the effectiveness of RAG on
the task over a state-of-the-art generation model. Evaluators also ﬁnd RAG generations to be more
speciﬁc by a large margin. Table 3 shows typical generations from each model.
Jeopardy questions often contain two separate pieces of information, and RAG-Token may perform
best because it can generate responses that combine content from several documents. Figure 2 shows
an example. When generating “Sun”, the posterior is high for document 2 which mentions “The
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c38" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
Open-domain QA results for RAG-Sequence, but performance peaks for RAG-Token at 10 retrieved
documents. Figure 3 (right) shows that retrieving more documents leads to higher Rouge-L for
RAG-Token at the expense of Bleu-1, but the effect is less pronounced for RAG-Sequence.
10 20 30 40 50
KRetrievedDocs
39
40
41
42
43
44NQ Exact Match RAG-Tok
RAG-Seq
10 20 30 40 50
KRetrievedDocs
40
50
60
70
80NQ Answer Recall @ K
RAG-Tok
RAG-Seq
Fixed DPR
BM25
10 20 30 40 50
KRetrievedDocs
48
50
52
54
56Bleu-1 / Rouge-L score
RAG-Tok R-L
RAG-Tok B-1
RAG-Seq R-L
RAG-Seq B-1
Figure 3: Left: NQ performance as more documents are retrieved. Center: Retrieval recall perfor-
mance in NQ. Right: MS-MARCO Bleu-1 and Rouge-L as more documents are retrieved.
5 Related Work
Single-Task Retrieval Prior work has shown that retrieval improves performance across a variety of
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c10" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
by θ that generates a current token based on a context of the previous i− 1 tokens y1:i−1, the original
input x and a retrieved passage z.
To train the retriever and generator end-to-end, we treat the retrieved document as a latent variable.
We propose two models that marginalize over the latent documents in different ways to produce a
distribution over generated text. In one approach, RAG-Sequence, the model uses the same document
to predict each target token. The second approach, RAG-Token, can predict each target token based
on a different document. In the following, we formally introduce both models and then describe the
pη and pθ components, as well as the training and decoding procedure.
2.1 Models
RAG-Sequence Model The RAG-Sequence model uses the same retrieved document to generate
the complete sequence. Technically, it treats the retrieved document as a single latent variable that
is marginalized to get the seq2seq probability p(y|x) via a top-K approximation. Concretely, the
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c16" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
token likelihood, hence we cannot solve it with a single beam search. Instead, we run beam search for
each document z, scoring each hypothesis using pθ(yi|x,z,y1:i−1). This yields a set of hypotheses
Y , some of which may not have appeared in the beams of all documents. To estimate the probability
of an hypothesis y we run an additional forward pass for each document z for which y does not
appear in the beam, multiply generator probability with pη(z|x) and then sum the probabilities across
beams for the marginals. We refer to this decoding procedure as “Thorough Decoding.” For longer
output sequences, |Y| can become large, requiring many forward passes. For more efﬁcient decoding,
we can make a further approximation that pθ(y|x,zi) ≈ 0 where y was not generated during beam
search from x,zi. This avoids the need to run additional forward passes once the candidate set Y has
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c34" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
[33, 59, 39], we also investigate generation diversity by calculating the ratio of distinct ngrams to
total ngrams generated by different models. Table 5 shows that RAG-Sequence’s generations are
more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing
any diversity-promoting decoding.
Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.
To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever
during training. As shown in Table 6, learned retrieval improves results for all tasks.
We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace
RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
</chunk>
```
</details>

## r026 (g017, test)

**Q:** What is index hot-swapping in RAG and why is it useful?

**Reference:** Replacing the non-parametric document index updates the model's knowledge at test time without retraining, unlike parametric-only models such as T5 or BART.

**Answer:**

Index hot-swapping refers to the ability of RAG to update its knowledge at test time by simply replacing its non-parametric memory index, without needing to retrain the model. This is useful because non-parametric memory models like RAG can have their knowledge easily updated at test time, whereas parametric-only models (e.g., T5, BART) require further training to adapt as the world changes. The paper demonstrates this by building two RAG indices (December 2016 and December 2018 Wikipedia dumps) and querying the NQ RAG model with the template “Who is {position}?” for 82 world leaders who had changed between the dates. RAG answered 70% correctly using the 2016 index for 2016 leaders and 68% using the 2018 index for 2018 leaders, but accuracy dropped sharply with mismatched indices (12% and 4%). This shows RAG's world knowledge can be updated simply by swapping the index.
- Index hot-swapping lets RAG update knowledge at test time without retraining, unlike parametric-only models like T5 or BART.
- A demonstration with 82 world leaders showed RAG's accuracy tracked the corresponding index (70%/68%) and dropped with mismatched indices (12%/4%), confirming knowledge update by index replacement.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c35" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
heavily entity-centric and thus well-suited for word overlap-based retrieval. Differentiable retrieval
improves results on all other tasks, especially for Open-Domain QA, where it is crucial.
Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge
can be easily updated at test time. Parametric-only models like T5 or BART need further training to
update their behavior as the world changes. To demonstrate, we build an index using the DrQA [5]
Wikipedia dump from December 2016 and compare outputs from RAG using this index to the newer
index from our main results (December 2018). We prepare a list of 82 world leaders who had changed
7
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c16" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
token likelihood, hence we cannot solve it with a single beam search. Instead, we run beam search for
each document z, scoring each hypothesis using pθ(yi|x,z,y1:i−1). This yields a set of hypotheses
Y , some of which may not have appeared in the beams of all documents. To estimate the probability
of an hypothesis y we run an additional forward pass for each document z for which y does not
appear in the beam, multiply generator probability with pη(z|x) and then sum the probabilities across
beams for the marginals. We refer to this decoding procedure as “Thorough Decoding.” For longer
output sequences, |Y| can become large, requiring many forward passes. For more efﬁcient decoding,
we can make a further approximation that pθ(y|x,zi) ≈ 0 where y was not generated during beam
search from x,zi. This avoids the need to run additional forward passes once the candidate set Y has
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c86" source="https://arxiv.org/pdf/2005.11401.pdf" page="19">
The non-parametric memory index does not consist of trainable parameters, but does consists of 21M
728 dimensional vectors, consisting of 15.3B values. These can be easily be stored at 8-bit ﬂoating
point precision to manage memory and disk footprints.
H Retrieval Collapse
In preliminary experiments, we observed that for some tasks such as story generation [11], the
retrieval component would “collapse” and learn to retrieve the same documents regardless of the
input. In these cases, once retrieval had collapsed, the generator would learn to ignore the documents,
and the RAG model would perform equivalently to BART. The collapse could be due to a less-explicit
requirement for factual knowledge in some tasks, or the longer target sequences, which could result
in less informative gradients for the retriever. Perez et al. [46] also found spurious retrieval results
when optimizing a retrieval component in order to improve performance on downstream tasks.
I Number of instances per dataset
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c37" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
RAG-Token 43.5 54.8 46.5 51.9 17.9 22.6 56.2 49.4 74.5 90.6RAG-Sequence 44.0 55.8 44.9 53.4 15.3 21.5 57.2 47.5
between these dates and use a template “Who is {position}?” (e.g. “Who is the President of Peru?”)
to query our NQ RAG model with each index. RAG answers 70% correctly using the 2016 index for
2016 world leaders and 68% using the 2018 index for 2018 world leaders. Accuracy with mismatched
indices is low (12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders).
This shows we can update RAG’s world knowledge by simply replacing its non-parametric memory.
Effect of Retrieving more documents Models are trained with either 5 or 10 retrieved latent
documents, and we do not observe signiﬁcant differences in performance between them. We have the
ﬂexibility to adjust the number of retrieved documents at test time, which can affect performance and
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c33" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
RAG-S This 14th century work is divided into 3 sections: "Inferno", "Purgatorio" & "Paradiso"
For 2-way classiﬁcation, we compare against Thorne and Vlachos [57], who train RoBERTa [35]
to classify the claim as true or false given the gold evidence sentence. RAG achieves an accuracy
within 2.7% of this model, despite being supplied with only the claim and retrieving its own evidence.
We also analyze whether documents retrieved by RAG correspond to documents annotated as gold
evidence in FEVER. We calculate the overlap in article titles between the top k documents retrieved
by RAG and gold evidence annotations. We ﬁnd that the top retrieved document is from a gold article
in 71% of cases, and a gold article is present in the top 10 retrieved articles in 90% of cases.
4.5 Additional Results
Generation Diversity Section 4.3 shows that RAG models are more factual and speciﬁc than
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
</chunk>
```
</details>

## r027 (g008, dev)

**Q:** What are the sizes of BERT-base and BERT-large?

**Reference:** BERT-base: L=12, H=768, A=12, 110M parameters. BERT-large: L=24, H=1024, A=16, 340M parameters.

**Answer:**

BERT-base and BERT-large differ in their number of Transformer layers, hidden size, number of self-attention heads, and total parameter count, as described in the BERT paper (Devlin et al., 2018).
- BERT-base has L=12 layers, hidden size H=768, 12 self-attention heads, and 110M total parameters; BERT-large has L=24 layers, hidden size H=1024, 16 heads, and 340M total parameters.
- BERT-base contains 110M parameters and BERT-large contains 340M parameters (corroborating the parameter counts).

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c41" source="https://arxiv.org/pdf/1810.04805.pdf" page="8">
the pre-training tasks. It is also perhaps surpris-
ing that we are able to achieve such signiﬁcant
improvements on top of models which are al-
ready quite large relative to the existing literature.
For example, the largest Transformer explored in
Vaswani et al. (2017) is (L=6, H=1024, A=16)
with 100M parameters for the encoder, and the
largest Transformer we have found in the literature
is (L=64, H=512, A=2) with 235M parameters
(Al-Rfou et al., 2018). By contrast, BERTBASE
contains 110M parameters and BERTLARGE con-
tains 340M parameters.
It has long been known that increasing the
model size will lead to continual improvements
on large-scale tasks such as machine translation
and language modeling, which is demonstrated
by the LM perplexity of held-out training data
shown in Table 6. However, we believe that
this is the ﬁrst work to demonstrate convinc-
ingly that scaling to extreme model sizes also
leads to large improvements on very small scale
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c29" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
GLUE leaderboard10, BERTLARGE obtains a score
of 80.5, compared to OpenAI GPT, which obtains
72.8 as of the date of writing.
We ﬁnd that BERTLARGE signiﬁcantly outper-
forms BERTBASE across all tasks, especially those
with very little training data. The effect of model
size is explored more thoroughly in Section 5.2.
4.2 SQuAD v1.1
The Stanford Question Answering Dataset
(SQuAD v1.1) is a collection of 100k crowd-
sourced question/answer pairs (Rajpurkar et al.,
2016). Given a question and a passage from
9The GLUE data set distribution does not include the Test
labels, and we only made a single GLUE evaluation server
submission for each of BERTBASE and BERTLARGE.
10https://gluebenchmark.com/leaderboard
Wikipedia containing the answer, the task is to
predict the answer text span in the passage.
As shown in Figure 1, in the question answer-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c14" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
of Transformers has become common and our im-
plementation is almost identical to the original,
we will omit an exhaustive background descrip-
tion of the model architecture and refer readers to
Vaswani et al. (2017) as well as excellent guides
such as “The Annotated Transformer.”2
In this work, we denote the number of layers
(i.e., Transformer blocks) as L, the hidden size as
H, and the number of self-attention heads as A.3
We primarily report results on two model sizes:
BERTBASE (L=12, H=768, A=12, Total Param-
eters=110M) and BERTLARGE (L=24, H=1024,
A=16, Total Parameters=340M).
BERTBASE was chosen to have the same model
size as OpenAI GPT for comparison purposes.
Critically, however, the BERT Transformer uses
bidirectional self-attention, while the GPT Trans-
former uses constrained self-attention where every
token can only attend to context to its left.4
1https://github.com/tensorﬂow/tensor2tensor
2http://nlp.seas.harvard.edu/2018/04/03/attention.html
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c11" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
BERT BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Question Paragraph
Start/End Span
BERT
E[CLS] E1 E[SEP]... EN E1’ ... EM’
C
 T1
 T[SEP]...
 TN
 T1’ ...
 TM’
[CLS] Tok 1 [SEP]... Tok N Tok 1 ... TokM
Masked Sentence A Masked Sentence B
Pre-training Fine-Tuning
NSP Mask LM Mask LM
Unlabeled Sentence A and B Pair 
SQuAD
Question Answer Pair
NERMNLI
Figure 1: Overall pre-training and ﬁne-tuning procedures for BERT. Apart from output layers, the same architec-
tures are used in both pre-training and ﬁne-tuning. The same pre-trained model parameters are used to initialize
models for different down-stream tasks. During ﬁne-tuning, all parameters are ﬁne-tuned. [CLS] is a special
symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating ques-
tions/answers).
ing and auto-encoder objectives have been used
for pre-training such models (Howard and Ruder,
</chunk>
```
</details>

## r028 (g001, dev)

**Q:** How many attention heads does the Transformer use, and what is the dimension of each head?

**Reference:** h = 8 parallel attention heads, each with d_k = d_v = d_model/h = 64.

**Answer:**

The Transformer uses h = 8 parallel attention heads. Each head uses dk = dv = dmodel/h = 64, where dmodel = 512.
- The Transformer employs h = 8 parallel attention heads.
- The dimension of each head is dk = dv = dmodel/h = 64.
- The model dimension dmodel is 512, so 512/8 = 64 per head.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c14" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
output values. These are concatenated and once again projected, resulting in the final values, as
depicted in Figure 2.
Multi-head attention allows the model to jointly attend to information from different representation
subspaces at different positions. With a single attention head, averaging inhibits this.
MultiHead(Q, K, V ) = Concat(head1, ..., headh)W O
where headi = Attention(QW Q i , KW K i , V W V i )
Where the projections are parameter matrices W Q i ∈ Rdmodel×dk , W K i ∈ Rdmodel×dk , W V i ∈ Rdmodel×dv
and W O ∈ Rhdv ×dmodel .
In this work we employ h = 8 parallel attention layers, or heads. For each of these we use
dk = dv = dmodel/h = 64. Due to the reduced dimension of each head, the total computational cost
is similar to that of single-head attention with full dimensionality.
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c9" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
Figure 1: The Transformer - model architecture.
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully
connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1,
respectively.
3.1 Encoder and Decoder Stacks
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-
wise fully connected feed-forward network. We employ a residual connection [11] around each of
the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is
LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer
itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding
layers, produce outputs of dimension dmodel = 512.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c15" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
• In "encoder-decoder attention" layers, the queries come from the previous decoder layer,
and the memory keys and values come from the output of the encoder. This allows every
position in the decoder to attend over all positions in the input sequence. This mimics the
typical encoder-decoder attention mechanisms in sequence-to-sequence models such as
[38, 2, 9].
• The encoder contains self-attention layers. In a self-attention layer all of the keys, values
and queries come from the same place, in this case, the output of the previous layer in the
encoder. Each position in the encoder can attend to all positions in the previous layer of the
encoder.
• Similarly, self-attention layers in the decoder allow each position in the decoder to attend to
all positions in the decoder up to and including that position. We need to prevent leftward
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c19" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
guarantees that we do not introduce any additional latency during inference compared to a ﬁne-tuned
model by construction.
4.2 APPLYING LORA TO TRANSFORMER
In principle, we can apply LoRA to any subset of weight matrices in a neural network to reduce the
number of trainable parameters. In the Transformer architecture, there are four weight matrices in
the self-attention module (Wq,Wk,Wv,Wo) and two in the MLP module. We treat Wq (or Wk, Wv)
as a single matrix of dimension dmodel×dmodel, even though the output dimension is usually sliced
into attention heads. We limit our study to only adapting the attention weights for downstream
tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity
and parameter-efﬁciency.We further study the effect on adapting different types of attention weight
matrices in a Transformer in Section 7.1. We leave the empirical investigation of adapting the MLP
layers, LayerNorm layers, and biases to a future work.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c11" source="https://arxiv.org/pdf/1706.03762.pdf" page="4">
Scaled Dot-Product Attention
 Multi-Head Attention
Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several
attention layers running in parallel.
of the values, where the weight assigned to each value is computed by a compatibility function of the
query with the corresponding key.
3.2.1 Scaled Dot-Product Attention
We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of
queries and keys of dimension dk, and values of dimension dv . We compute the dot products of the
query with all keys, divide each by √dk, and apply a softmax function to obtain the weights on the
values.
In practice, we compute the attention function on a set of queries simultaneously, packed together
into a matrix Q. The keys and values are also packed together into matrices K and V . We compute
the matrix of outputs as:
Attention(Q, K, V ) = softmax( QK T √dk )V (1)
</chunk>
```
</details>

## r029 (g017, test)

**Q:** What is index hot-swapping in RAG and why is it useful?

**Reference:** Replacing the non-parametric document index updates the model's knowledge at test time without retraining, unlike parametric-only models such as T5 or BART.

**Answer:**

Index hot-swapping in RAG is a technique that allows the model's non-parametric memory (the retrieval index) to be replaced or updated at test time without any retraining. This is useful because it enables RAG to update its world knowledge quickly and easily as information changes, unlike purely parametric models (such as T5 or BART) which require further training to update their behavior. A key demonstration showed that RAG could accurately answer questions about world leaders by simply swapping between a 2016 and a 2018 Wikipedia index, achieving high accuracy with the matching index and low accuracy with mismatched indices, proving that knowledge can be updated by simply replacing the non-parametric memory.
- Index hot-swapping is useful because it allows RAG's knowledge to be updated at test time without further training, unlike parametric-only models.
- RAG's world knowledge can be updated by simply replacing its non-parametric memory, demonstrated by high accuracy with matching indices and low accuracy with mismatched indices for world leader queries.
- The RAG paper explicitly states that the retrieval index can be hot-swapped to update the model without requiring any retraining.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c35" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
heavily entity-centric and thus well-suited for word overlap-based retrieval. Differentiable retrieval
improves results on all other tasks, especially for Open-Domain QA, where it is crucial.
Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge
can be easily updated at test time. Parametric-only models like T5 or BART need further training to
update their behavior as the world changes. To demonstrate, we build an index using the DrQA [5]
Wikipedia dump from December 2016 and compare outputs from RAG using this index to the newer
index from our main results (December 2018). We prepare a list of 82 world leaders who had changed
7
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c37" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
RAG-Token 43.5 54.8 46.5 51.9 17.9 22.6 56.2 49.4 74.5 90.6RAG-Sequence 44.0 55.8 44.9 53.4 15.3 21.5 57.2 47.5
between these dates and use a template “Who is {position}?” (e.g. “Who is the President of Peru?”)
to query our NQ RAG model with each index. RAG answers 70% correctly using the 2016 index for
2016 world leaders and 68% using the 2018 index for 2018 world leaders. Accuracy with mismatched
indices is low (12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders).
This shows we can update RAG’s world knowledge by simply replacing its non-parametric memory.
Effect of Retrieving more documents Models are trained with either 5 or 10 retrieved latent
documents, and we do not observe signiﬁcant differences in performance between them. We have the
ﬂexibility to adjust the number of retrieved documents at test time, which can affect performance and
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c44" source="https://arxiv.org/pdf/2005.11401.pdf" page="9">
found that people prefer RAG’s generation over purely parametric BART, ﬁnding RAG more factual
and speciﬁc. We conducted an thorough investigation of the learned retrieval component, validating
its effectiveness, and we illustrated how the retrieval index can be hot-swapped to update the model
without requiring any retraining. In future work, it may be fruitful to investigate if the two components
can be jointly pre-trained from scratch, either with a denoising objective similar to BART or some
another objective. Our work opens up new research directions on how parametric and non-parametric
memories interact and how to most effectively combine them, showing promise in being applied to a
wide variety of NLP tasks.
9
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c79" source="https://arxiv.org/pdf/2005.11401.pdf" page="17">
training and inference can be run on one GPU. We ﬁnd that doing Maximum Inner Product Search
with FAISS is sufﬁciently fast on CPU, so we store document index vectors on CPU, requiring ∼ 100
GB of CPU memory for all of Wikipedia. After submission, We have ported our code to HuggingFace
Transformers [66]3, which achieves equivalent performance to the previous version but is a cleaner
and easier to use implementation. This version is also open-sourced. We also compress the document
index using FAISS’s compression tools, reducing the CPU memory requirement to 36GB. Scripts to
run experiments with RAG can be found at https://github.com/huggingface/transformers/
blob/master/examples/rag/README.md and an interactive demo of a RAG model can be found
at https://huggingface.co/rag/
2https://github.com/pytorch/fairseq
3https://github.com/huggingface/transformers
17
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c12" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
pRAG-Token(y|x) ≈
N∏
i
∑
z∈top-k(p(·|x))
pη(z|x)pθ(yi|x,z,y1:i−1)
Finally, we note that RAG can be used for sequence classiﬁcation tasks by considering the target class
as a target sequence of length one, in which case RAG-Sequence and RAG-Token are equivalent.
2.2 Retriever: DPR
The retrieval component pη(z|x) is based on DPR [26]. DPR follows a bi-encoder architecture:
pη(z|x) ∝ exp
(
d(z)⊤q(x) ) d(z) = BERTd(z), q(x) = BERTq(x)
where d(z) is a dense representation of a document produced by a BERTBASE document encoder [8],
and q(x) a query representation produced by a query encoder, also based on BERTBASE. Calculating
top-k(pη(·|x)), the list of k documents z with highest prior probability pη(z|x), is a Maximum Inner
Product Search (MIPS) problem, which can be approximately solved in sub-linear time [23]. We use
a pre-trained bi-encoder from DPR to initialize our retriever and to build the document index. This
</chunk>
```
</details>

## r030 (g011, dev)

**Q:** What GLUE score and SQuAD v1.1 Test F1 does BERT report?

**Reference:** GLUE score 80.5% (7.7 point absolute improvement) and SQuAD v1.1 Test F1 93.2.

**Answer:**

According to the BERT paper, BERTLARGE obtains a GLUE score of 80.5 and the best SQuAD v1.1 Test F1 of 93.2 (with TriviaQA fine-tuning in the ensemble). The abstract also frames these as improvements: GLUE to 80.5% (7.7 point absolute improvement) and SQuAD v1.1 Test F1 to 93.2 (1.5 point absolute improvement).
- BERT reports a GLUE score of 80.5 and SQuAD v1.1 Test F1 of 93.2.
- BERTLARGE obtains a GLUE score of 80.5.
- The best SQuAD v1.1 system (BERTLARGE ensemble + TriviaQA) reports Test F1 of 93.2.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c29" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
GLUE leaderboard10, BERTLARGE obtains a score
of 80.5, compared to OpenAI GPT, which obtains
72.8 as of the date of writing.
We ﬁnd that BERTLARGE signiﬁcantly outper-
forms BERTBASE across all tasks, especially those
with very little training data. The effect of model
size is explored more thoroughly in Section 5.2.
4.2 SQuAD v1.1
The Stanford Question Answering Dataset
(SQuAD v1.1) is a collection of 100k crowd-
sourced question/answer pairs (Rajpurkar et al.,
2016). Given a question and a passage from
9The GLUE data set distribution does not include the Test
labels, and we only made a single GLUE evaluation server
submission for each of BERTBASE and BERTLARGE.
10https://gluebenchmark.com/leaderboard
Wikipedia containing the answer, the task is to
predict the answer text span in the passage.
As shown in Figure 1, in the question answer-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c1" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
sults on eleven natural language processing
tasks, including pushing the GLUE score to
80.5% (7.7% point absolute improvement),
MultiNLI accuracy to 86.7% (4.6% absolute
improvement), SQuAD v1.1 question answer-
ing Test F1 to 93.2 (1.5 point absolute im-
provement) and SQuAD v2.0 Test F1 to 83.1
(5.1 point absolute improvement).
1 Introduction
Language model pre-training has been shown to
be effective for improving many natural language
processing tasks (Dai and Le, 2015; Peters et al.,
2018a; Radford et al., 2018; Howard and Ruder,
2018). These include sentence-level tasks such as
natural language inference (Bowman et al., 2015;
Williams et al., 2018) and paraphrasing (Dolan
and Brockett, 2005), which aim to predict the re-
lationships between sentences by analyzing them
holistically, as well as token-level tasks such as
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c33" source="https://arxiv.org/pdf/1810.04805.pdf" page="7">
Table 3: SQuAD 2.0 results. We exclude entries that
use BERT as one of their components.
tuning data, we only lose 0.1-0.4 F1, still outper-
forming all existing systems by a wide margin.12
4.3 SQuAD v2.0
The SQuAD 2.0 task extends the SQuAD 1.1
problem deﬁnition by allowing for the possibility
that no short answer exists in the provided para-
graph, making the problem more realistic.
We use a simple approach to extend the SQuAD
v1.1 BERT model for this task. We treat ques-
tions that do not have an answer as having an an-
swer span with start and end at the [CLS] to-
ken. The probability space for the start and end
answer span positions is extended to include the
position of the [CLS] token. For prediction, we
compare the score of the no-answer span: snull =
S·C + E·C to the score of the best non-null span
12The TriviaQA data we used consists of paragraphs from
TriviaQA-Wiki formed of the ﬁrst 400 tokens in documents,
that contain at least one of the provided possible answers.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c32" source="https://arxiv.org/pdf/1810.04805.pdf" page="7">
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human - - 82.3 91.2
#1 Ensemble - nlnet - - 86.0 91.7
#2 Ensemble - QANet - - 84.5 90.5
Published
BiDAF+ELMo (Single) - 85.6 - 85.8
R.M. Reader (Ensemble) 81.2 87.9 82.3 88.5
Ours
BERTBASE (Single) 80.8 88.5 - -
BERTLARGE (Single) 84.1 90.9 - -
BERTLARGE (Ensemble) 85.8 91.8 - -
BERTLARGE (Sgl.+TriviaQA) 84.2 91.1 85.1 91.8
BERTLARGE (Ens.+TriviaQA) 86.2 92.2 87.4 93.2
Table 2: SQuAD 1.1 results. The BERT ensemble
is 7x systems which use different pre-training check-
points and ﬁne-tuning seeds.
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human 86.3 89.0 86.9 89.5
#1 Single - MIR-MRC (F-Net) - - 74.8 78.0
#2 Single - nlnet - - 74.2 77.1
Published
unet (Ensemble) - - 71.4 74.9
SLQA+ (Single) - 71.4 74.4
Ours
BERTLARGE (Single) 78.7 81.9 80.0 83.1
Table 3: SQuAD 2.0 results. We exclude entries that
use BERT as one of their components.
tuning data, we only lose 0.1-0.4 F1, still outper-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c31" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
sum of the log-likelihoods of the correct start and
end positions. We ﬁne-tune for 3 epochs with a
learning rate of 5e-5 and a batch size of 32.
Table 2 shows top leaderboard entries as well
as results from top published systems (Seo et al.,
2017; Clark and Gardner, 2018; Peters et al.,
2018a; Hu et al., 2018). The top results from the
SQuAD leaderboard do not have up-to-date public
system descriptions available,11 and are allowed to
use any public data when training their systems.
We therefore use modest data augmentation in
our system by ﬁrst ﬁne-tuning on TriviaQA (Joshi
et al., 2017) befor ﬁne-tuning on SQuAD.
Our best performing system outperforms the top
leaderboard system by +1.5 F1 in ensembling and
+1.3 F1 as a single system. In fact, our single
BERT model outperforms the top ensemble sys-
tem in terms of F1 score. Without TriviaQA ﬁne-
11QANet is described in Yu et al. (2018), but the system
has improved substantially after publication.
</chunk>
```
</details>

## r031 (g016, test)

**Q:** Which RAG components are updated during fine-tuning?

**Reference:** Only the query encoder and the BART generator; the document encoder and index stay fixed.

**Answer:**

During fine-tuning, RAG keeps the document encoder (and the document index) fixed, and only updates the query encoder (BERTq) and the BART generator. Additionally, in the retrieval ablations, the retriever can be frozen during training to isolate its contribution, but the standard fine-tuning setup updates the query encoder and the generator.
- During fine-tuning, only the query encoder BERTq and the BART generator are updated; the document encoder and index are kept fixed.
- In retrieval ablations, the retriever can be frozen during training, confirming that the retriever (query encoder) is otherwise part of the trained components.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c15" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
minimize the negative marginal log-likelihood of each target, ∑ j− log p(yj|xj) using stochastic
gradient descent with Adam [28]. Updating the document encoder BERTd during training is costly as
it requires the document index to be periodically updated as REALM does during pre-training [20].
We do not ﬁnd this step necessary for strong performance, and keep the document encoder (and
index) ﬁxed, only ﬁne-tuning the query encoder BERTq and the BART generator.
2.5 Decoding
At test time, RAG-Sequence and RAG-Token require different ways to approximate arg maxyp(y|x).
RAG-Token The RAG-Token model can be seen as a standard, autoregressive seq2seq genera-
tor with transition probability: p′ θ(yi|x,y1:i−1) = ∑ z∈top-k(p(·|x)) pη(zi|x)pθ(yi|x,zi,y1:i−1) To
decode, we can plug p′ θ(yi|x,y1:i−1) into a standard beam decoder.
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c38" source="https://arxiv.org/pdf/2106.09685.pdf" page="9">
Fine-tuning retrains a model pre-trained on general domains to a speciﬁc task Devlin et al. (2019b);
Radford et al. (a). Variants of it include learning just a subset of the parameters Devlin et al. (2019b);
Collobert & Weston (2008), yet practitioners often retrain all of them to maximize the downstream
performance. However, the enormity of GPT-3 175B makes it challenging to perform ﬁne-tuning in
the usual way due to the large checkpoint it produces and the high hardware barrier to entry since it
has the same memory footprint as pre-training.
Parameter-Efﬁcient Adaptation. Many have proposed inserting adapter layers between existing
layers in a neural network (Houlsby et al., 2019; Rebufﬁ et al., 2017; Lin et al., 2020). Our method
uses a similar bottleneck structure to impose a low-rank constraint on the weight updates. The
key functional difference is that our learned weights can be merged with the main weights during
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c44" source="https://arxiv.org/pdf/2005.11401.pdf" page="9">
found that people prefer RAG’s generation over purely parametric BART, ﬁnding RAG more factual
and speciﬁc. We conducted an thorough investigation of the learned retrieval component, validating
its effectiveness, and we illustrated how the retrieval index can be hot-swapped to update the model
without requiring any retraining. In future work, it may be fruitful to investigate if the two components
can be jointly pre-trained from scratch, either with a denoising objective similar to BART or some
another objective. Our work opens up new research directions on how parametric and non-parametric
memories interact and how to most effectively combine them, showing promise in being applied to a
wide variety of NLP tasks.
9
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c34" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
[33, 59, 39], we also investigate generation diversity by calculating the ratio of distinct ngrams to
total ngrams generated by different models. Table 5 shows that RAG-Sequence’s generations are
more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing
any diversity-promoting decoding.
Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.
To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever
during training. As shown in Table 6, learned retrieval improves results for all tasks.
We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace
RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c16" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
token likelihood, hence we cannot solve it with a single beam search. Instead, we run beam search for
each document z, scoring each hypothesis using pθ(yi|x,z,y1:i−1). This yields a set of hypotheses
Y , some of which may not have appeared in the beams of all documents. To estimate the probability
of an hypothesis y we run an additional forward pass for each document z for which y does not
appear in the beam, multiply generator probability with pη(z|x) and then sum the probabilities across
beams for the marginals. We refer to this decoding procedure as “Thorough Decoding.” For longer
output sequences, |Y| can become large, requiring many forward passes. For more efﬁcient decoding,
we can make a further approximation that pθ(y|x,zi) ≈ 0 where y was not generated during beam
search from x,zi. This avoids the need to run additional forward passes once the candidate set Y has
</chunk>
```
</details>

## r032 (g007, test)

**Q:** What corpora was BERT pre-trained on?

**Reference:** BooksCorpus (800M words) and English Wikipedia (2,500M words, text passages only).

**Answer:**

According to the source, BERT was pre-trained on the BooksCorpus (800M words) and Wikipedia (2,500M words).
- BERT was pre-trained on the BooksCorpus (800M words) and Wikipedia (2,500M words).

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c0" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
BERT: Pre-training of Deep Bidirectional Transformers for
Language Understanding
Jacob Devlin Ming-Wei Chang Kenton Lee Kristina Toutanova
Google AI Language
{jacobdevlin,mingweichang,kentonl,kristout}@google.com
Abstract
We introduce a new language representa-
tion model called BERT, which stands for
Bidirectional Encoder Representations from
Transformers. Unlike recent language repre-
sentation models (Peters et al., 2018a; Rad-
ford et al., 2018), BERT is designed to pre-
train deep bidirectional representations from
unlabeled text by jointly conditioning on both
left and right context in all layers. As a re-
sult, the pre-trained BERT model can be ﬁne-
tuned with just one additional output layer
to create state-of-the-art models for a wide
range of tasks, such as question answering and
language inference, without substantial task-
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c6" source="https://arxiv.org/pdf/1810.04805.pdf" page="2">
• We show that pre-trained representations reduce
the need for many heavily-engineered task-
speciﬁc architectures. BERT is the ﬁrst ﬁne-
tuning based representation model that achieves
state-of-the-art performance on a large suite
of sentence-level and token-level tasks, outper-
forming many task-speciﬁc architectures.
• BERT advances the state of the art for eleven
NLP tasks. The code and pre-trained mod-
els are available at https://github.com/
google-research/bert.
2 Related Work
There is a long history of pre-training general lan-
guage representations, and we brieﬂy review the
most widely-used approaches in this section.
2.1 Unsupervised Feature-based Approaches
Learning widely applicable representations of
words has been an active area of research for
decades, including non-neural (Brown et al., 1992;
Ando and Zhang, 2005; Blitzer et al., 2006) and
neural (Mikolov et al., 2013; Pennington et al.,
2014) methods. Pre-trained word embeddings
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c68" source="https://arxiv.org/pdf/1810.04805.pdf" page="13">
training loss is the sum of the mean masked LM
likelihood and the mean next sentence prediction
likelihood.
Training of BERTBASE was performed on 4
Cloud TPUs in Pod conﬁguration (16 TPU chips
total).13 Training of BERTLARGE was performed
on 16 Cloud TPUs (64 TPU chips total). Each pre-
training took 4 days to complete.
Longer sequences are disproportionately expen-
sive because attention is quadratic to the sequence
length. To speed up pretraing in our experiments,
we pre-train the model with sequence length of
128 for 90% of the steps. Then, we train the rest
10% of the steps of sequence of 512 to learn the
positional embeddings.
A.3 Fine-tuning Procedure
For ﬁne-tuning, most model hyperparameters are
the same as in pre-training, with the exception of
the batch size, learning rate, and number of train-
ing epochs. The dropout probability was always
kept at 0.1. The optimal hyperparameter values
are task-speciﬁc, but we found the following range
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c5" source="https://arxiv.org/pdf/1810.04805.pdf" page="2">
word based only on its context. Unlike left-to-
right language model pre-training, the MLM ob-
jective enables the representation to fuse the left
and the right context, which allows us to pre-
train a deep bidirectional Transformer. In addi-
tion to the masked language model, we also use
a “next sentence prediction” task that jointly pre-
trains text-pair representations. The contributions
of our paper are as follows:
• We demonstrate the importance of bidirectional
pre-training for language representations. Un-
like Radford et al. (2018), which uses unidirec-
tional language models for pre-training, BERT
uses masked language models to enable pre-
trained deep bidirectional representations. This
is also in contrast to Peters et al. (2018a), which
uses a shallow concatenation of independently
trained left-to-right and right-to-left LMs.
• We show that pre-trained representations reduce
the need for many heavily-engineered task-
speciﬁc architectures. BERT is the ﬁrst ﬁne-
</chunk>
```
</details>

## r033 (g022, test)

**Q:** Which attention weight matrices does LoRA adapt in most experiments, and which choice performed best?

**Reference:** W_q and W_v; adapting both gave the best overall performance for a fixed parameter budget.

**Answer:**

In most experiments, LoRA is applied only to the query and value weight matrices (Wq and Wv) of the self-attention module, while other layers (MLP, LayerNorm, biases) are frozen. In the ablation study (Table 5, GPT-3 175B, 18M trainable parameters), adapting both Wq and Wv yielded the best overall performance, beating adapting a single type of weights with a larger rank.
- In most experiments, LoRA is applied only to Wq and Wv for simplicity.
- LoRA adapts only attention weight matrices, leaving MLP modules frozen.
- Adapting both Wq and Wv gave the best overall performance in the Table 5 ablation.
- Adapting both Wq and Wv (r=4) outperformed adapting a single weight type with a larger rank (r=8).

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c43" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
to maximize downstream performance? 2) Is the “optimal” adaptation matrix ∆W really rank-
deﬁcient? If so, what is a good rank to use in practice? 3) What is the connection between ∆W and
W ? Does ∆W highly correlate with W ? How large is ∆W comparing to W ?
We believe that our answers to question (2) and (3) shed light on the fundamental principles of using
pre-trained language models for downstream tasks, which is a critical topic in NLP.
7.1 WHICH WEIGHT MATRICES IN TRANSFORMER SHOULD WE APPLY LORA TO?
Given a limited parameter budget, which types of weights should we adapt with LoRA to obtain
the best performance on downstream tasks? As mentioned in Section 4.2, we only consider weight
matrices in the self-attention module. We set a parameter budget of 18M (roughly 35MB if stored
in FP16) on GPT-3 175B, which corresponds to r = 8 if we adapt one type of attention weights or
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c44" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
# of Trainable Parameters = 18M
Weight Type Wq Wk Wv Wo Wq,Wk Wq,Wv Wq,Wk,Wv,Wo
Rank r 8 8 8 8 4 4 2
WikiSQL (±0.5%) 70.4 70.0 73.0 73.2 71.4 73.7 73.7
MultiNLI (±0.1%) 91.0 90.8 91.0 91.3 91.3 91.3 91.7
Table 5: Validation accuracy on WikiSQL and MultiNLI after applying LoRA to different types of
attention weights in GPT-3, given the same number of trainable parameters. Adapting both Wq and
Wv gives the best performance overall. We ﬁnd the standard deviation across random seeds to be
consistent for a given dataset, which we report in the ﬁrst column.
Note that putting all the parameters in ∆Wq or ∆Wk results in signiﬁcantly lower performance,
while adapting both Wq and Wv yields the best result. This suggests that even a rank of four
captures enough information in ∆W such that it is preferable to adapt more weight matrices than
adapting a single type of weights with a larger rank.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c19" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
guarantees that we do not introduce any additional latency during inference compared to a ﬁne-tuned
model by construction.
4.2 APPLYING LORA TO TRANSFORMER
In principle, we can apply LoRA to any subset of weight matrices in a neural network to reduce the
number of trainable parameters. In the Transformer architecture, there are four weight matrices in
the self-attention module (Wq,Wk,Wv,Wo) and two in the MLP module. We treat Wq (or Wk, Wv)
as a single matrix of dimension dmodel×dmodel, even though the output dimension is usually sliced
into attention heads. We limit our study to only adapting the attention weights for downstream
tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity
and parameter-efﬁciency.We further study the effect on adapting different types of attention weight
matrices in a Transformer in Section 7.1. We leave the empirical investigation of adapting the MLP
layers, LayerNorm layers, and biases to a future work.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c17" source="https://arxiv.org/pdf/2106.09685.pdf" page="4">
a subset of the pre-trained parameters. LoRA takes a step further and does not require the accumu-
lated gradient update to weight matrices to have full-rank during adaptation. This means that when
applying LoRA to all weight matrices and training all biases2, we roughly recover the expressive-
ness of full ﬁne-tuning by setting the LoRA rank r to the rank of the pre-trained weight matrices. In
other words, as we increase the number of trainable parameters 3, training LoRA roughly converges
to training the original model, while adapter-based methods converges to an MLP and preﬁx-based
methods to a model that cannot take long input sequences.
No Additional Inference Latency. When deployed in production, we can explicitly compute and
store W = W0 + BA and perform inference as usual. Note that both W0 and BA are in Rd×k.
When we need to switch to another downstream task, we can recover W0 by subtracting BA and
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c28" source="https://arxiv.org/pdf/2106.09685.pdf" page="6">
is very similar to another deign proposed in Pfeiffer et al. (2021), which we call AdapterP. We also
include another baseline call AdapterDrop (R¨uckl´e et al., 2020) which drops some adapter layers for
greater efﬁciency (AdapterD). We cite numbers from prior works whenever possible to maximize
the number of baselines we compare with; they are in rows with an asterisk (*) in the ﬁrst column.
In all cases, we have |Θ| = ˆLAdpt×(2×dmodel×r +r +dmodel)+2× ˆLLN×dmodel where ˆLAdpt
is the number of adapter layers and ˆLLN the number of trainable LayerNorms (e.g., in AdapterL).
LoRA adds trainable pairs of rank decomposition matrices in parallel to existing weight matrices.
As mentioned in Section 4.2, we only apply LoRA to Wq and Wv in most experiments for simplicity.
The number of trainable parameters is determined by the rank r and the shape of the original weights:
|Θ| = 2 × ˆLLoRA×dmodel×r, where ˆLLoRA is the number of weight matrices we apply LoRA to.
6
</chunk>
```
</details>

## r034 (g014, dev)

**Q:** Which retriever and generator does RAG use?

**Reference:** A DPR bi-encoder retriever (BERT-base document and query encoders) and a BART-large seq2seq generator.

**Answer:**

RAG uses a Dense Passage Retriever (DPR) as its retriever and BART as its seq2seq generator. The retriever provides latent documents conditioned on the input, and the BART generator conditions on both these documents and the input to produce the output.
- RAG uses the Dense Passage Retriever (DPR) as its retriever and BART as its seq2seq generator.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c34" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
[33, 59, 39], we also investigate generation diversity by calculating the ratio of distinct ngrams to
total ngrams generated by different models. Table 5 shows that RAG-Sequence’s generations are
more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing
any diversity-promoting decoding.
Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.
To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever
during training. As shown in Table 6, learned retrieval improves results for all tasks.
We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace
RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c6" source="https://arxiv.org/pdf/2005.11401.pdf" page="2">
retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on
the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with
the input to generate the output. We marginalize the latent documents with a top-K approximation,
either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token
basis (where different documents are responsible for different tokens). Like T5 [51] or BART, RAG
can be ﬁne-tuned on any seq2seq task, whereby both the generator and retriever are jointly learned.
There has been extensive previous work proposing architectures to enrich systems with non-parametric
memory which are trained from scratch for speciﬁc tasks, e.g. memory networks [64, 55], stack-
augmented networks [25] and memory layers [30]. In contrast, we explore a setting where both
parametric and non-parametric memory components are pre-trained and pre-loaded with extensive
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c8" source="https://arxiv.org/pdf/2005.11401.pdf" page="2">
generation, and we ﬁnd that our models generate responses that are more factual, speciﬁc, and
diverse than a BART baseline. For FEVER [56] fact veriﬁcation, we achieve results within 4.3% of
state-of-the-art pipeline models which use strong retrieval supervision. Finally, we demonstrate that
the non-parametric memory can be replaced to update the models’ knowledge as the world changes.1
2 Methods
We explore RAG models, which use the input sequence x to retrieve text documents z and use them
as additional context when generating the target sequence y. As shown in Figure 1, our models
leverage two components: (i) a retriever pη(z|x) with parameters η that returns (top-K truncated)
distributions over text passages given a query x and (ii) a generator pθ(yi|x,z,y1:i−1) parametrized
1Code to run experiments with RAG has been open-sourced as part of the HuggingFace Transform-
ers Library [66] and can be found at https://github.com/huggingface/transformers/blob/master/
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c11" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
is marginalized to get the seq2seq probability p(y|x) via a top-K approximation. Concretely, the
top K documents are retrieved using the retriever, and the generator produces the output sequence
probability for each document, which are then marginalized,
pRAG-Sequence(y|x) ≈
∑
z∈top-k(p(·|x))
pη(z|x)pθ(y|x,z) =
∑
z∈top-k(p(·|x))
pη(z|x)
N∏
i
pθ(yi|x,z,y1:i−1)
RAG-Token Model In the RAG-Token model we can draw a different latent document for each
target token and marginalize accordingly. This allows the generator to choose content from several
documents when producing an answer. Concretely, the top K documents are retrieved using the
retriever, and then the generator produces a distribution for the next output token for each document,
before marginalizing, and repeating the process with the following output token, Formally, we deﬁne:
pRAG-Token(y|x) ≈
N∏
i
∑
z∈top-k(p(·|x))
pη(z|x)pθ(yi|x,z,y1:i−1)
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c24" source="https://arxiv.org/pdf/2005.11401.pdf" page="5">
4 Results
4.1 Open-domain Question Answering
Table 1 shows results for RAG along with state-of-the-art models. On all four open-domain QA
tasks, RAG sets a new state of the art (only on the T5-comparable split for TQA). RAG combines
the generation ﬂexibility of the “closed-book” (parametric only) approaches and the performance of
"open-book" retrieval-based approaches. Unlike REALM and T5+SSM, RAG enjoys strong results
without expensive, specialized “salient span masking” pre-training [20]. It is worth noting that RAG’s
retriever is initialized using DPR’s retriever, which uses retrieval supervision on Natural Questions
and TriviaQA. RAG compares favourably to the DPR QA system, which uses a BERT-based “cross-
encoder” to re-rank documents, along with an extractive reader. RAG demonstrates that neither a
re-ranker nor extractive reader is necessary for state-of-the-art performance.
There are several advantages to generating answers even when it is possible to extract them. Docu-
</chunk>
```
</details>

## r035 (g019, dev)

**Q:** By how much does LoRA reduce trainable parameters and GPU memory compared to fine-tuning GPT-3 175B?

**Reference:** Trainable parameters by 10,000 times and GPU memory by 3 times.

**Answer:**

Compared to GPT-3 175B fine-tuned with Adam, LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times.
- Compared to GPT-3 175B fine-tuned with Adam, LoRA reduces trainable parameters by 10,000× and GPU memory by 3×.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c1" source="https://arxiv.org/pdf/2106.09685.pdf" page="1">
layer of the Transformer architecture, greatly reducing the number of trainable pa-
rameters for downstream tasks. Compared to GPT-3 175B ﬁne-tuned with Adam,
LoRA can reduce the number of trainable parameters by 10,000 times and the
GPU memory requirement by 3 times. LoRA performs on-par or better than ﬁne-
tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite hav-
ing fewer trainable parameters, a higher training throughput, and, unlike adapters,
no additional inference latency. We also provide an empirical investigation into
rank-deﬁciency in language model adaptation, which sheds light on the efﬁcacy of
LoRA. We release a package that facilitates the integration of LoRA with PyTorch
models and provide our implementations and model checkpoints for RoBERTa,
DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.
1 INTRODUCTION
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
h
𝐵 = 0
𝐴 = 𝒩(0, 𝜎2)
𝑑
𝑟
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
f(x)
𝑑
Figure 1: Our reparametriza-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c21" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
during training on GPT-3 175B compared to full ﬁne-tuning5 as we do not need to calculate the
gradient for the vast majority of the parameters.
LoRA also has its limitations. For example, it is not straightforward to batch inputs to different tasks
with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate
additional inference latency. Though it is possible to not merge the weights and dynamically choose
the LoRA modules to use for samples in a batch for scenarios where latency is not critical.
5 EMPIRICAL EXPERIMENTS
We evaluate the downstream task performance of LoRA on RoBERTa (Liu et al., 2019), De-
BERTa (He et al., 2021), and GPT-2 (Radford et al., b), before scaling up to GPT-3 175B (Brown
et al., 2020). Our experiments cover a wide range of tasks, from natural language understanding
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c23" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
to the pre-trained weights and biases, and all model parameters undergo gradient updates.A simple
variant is to update only some layers while freezing others. We include one such baseline reported
in prior work (Li & Liang, 2021) on GPT-2, which adapts just the last two layers (FTTop2).
4We still need the 350GB model during deployment; however, storing 100 adapted models only requires
350GB + 35MB * 100 ≈ 354GB as opposed to 100 * 350GB ≈ 35TB.
5For GPT-3 175B, the training throughput for full ﬁne-tuning is 32.5 tokens/s per V100 GPU; with the same
number of weight shards for model parallelism, the throughput is 43.1 tokens/s per V100 GPU for LoRA.
5
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c87" source="https://arxiv.org/pdf/2106.09685.pdf" page="21">
MultiNLI, the combination of LoRA+PE doesn’t perform better than LoRA, possibly because LoRA
on its own already achieves performance comparable to the human baseline. Secondly, we notice
that LoRA+PL performs slightly worse than LoRA even with more trainable parameters. We at-
tribute this to the fact that preﬁx-layer tuning is very sensitive to the choice of learning rate and thus
makes the optimization of LoRA weights more difﬁcult in LoRA+PL.
F ADDITIONAL EMPIRICAL EXPERIMENTS
F.1 ADDITIONAL EXPERIMENTS ON GPT-2
We also repeat our experiment on DART (Nan et al., 2020) and WebNLG (Gardent et al., 2017)
following the setup of Li & Liang (2021). The result is shown in Table 13. Similar to our result
on E2E NLG Challenge, reported in Section 5, LoRA performs better than or at least on-par with
preﬁx-based approaches given the same number of trainable parameters.
Method # Trainable DART
Parameters BLEU↑ MET↑ TER↓
GPT-2 Medium
Fine-Tune 354M 46.2 0.39 0.46
AdapterL 0.37M 42.4 0.36 0.48
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c5" source="https://arxiv.org/pdf/2106.09685.pdf" page="2">
adaptation instead, while keeping the pre-trained weights frozen, as shown in Figure 1. Using GPT-3
175B as an example, we show that a very low rank (i.e., r in Figure 1 can be one or two) sufﬁces even
when the full rank (i.e., d) is as high as 12,288, making LoRA both storage- and compute-efﬁcient.
LoRA possesses several key advantages.
• A pre-trained model can be shared and used to build many small LoRA modules for dif-
ferent tasks. We can freeze the shared model and efﬁciently switch tasks by replacing the
matrices A and B in Figure 1, reducing the storage requirement and task-switching over-
head signiﬁcantly.
• LoRA makes training more efﬁcient and lowers the hardware barrier to entry by up to 3
times when using adaptive optimizers since we do not need to calculate the gradients or
maintain the optimizer states for most parameters. Instead, we only optimize the injected,
much smaller low-rank matrices.
</chunk>
```
</details>

## r036 (g005, dev)

**Q:** How many layers are in the Transformer's encoder and decoder stacks?

**Reference:** Both the encoder and the decoder are stacks of N = 6 identical layers.

**Answer:**

Both the encoder and decoder stacks in the Transformer consist of N = 6 identical layers each.
- The encoder is composed of a stack of N = 6 identical layers.
- The decoder is also composed of a stack of N = 6 identical layers.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c9" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
Figure 1: The Transformer - model architecture.
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully
connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1,
respectively.
3.1 Encoder and Decoder Stacks
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-
wise fully connected feed-forward network. We employ a residual connection [11] around each of
the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is
LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer
itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding
layers, produce outputs of dimension dmodel = 512.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c10" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
layers, produce outputs of dimension dmodel = 512.
Decoder: The decoder is also composed of a stack of N = 6 identical layers. In addition to the two
sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head
attention over the output of the encoder stack. Similar to the encoder, we employ residual connections
around each of the sub-layers, followed by layer normalization. We also modify the self-attention
sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This
masking, combined with fact that the output embeddings are offset by one position, ensures that the
predictions for position i can depend only on the known outputs at positions less than i.
3.2 Attention
An attention function can be described as mapping a query and a set of key-value pairs to an output,
where the query, keys, values, and output are all vectors. The output is computed as a weighted sum
3
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c15" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
• In "encoder-decoder attention" layers, the queries come from the previous decoder layer,
and the memory keys and values come from the output of the encoder. This allows every
position in the decoder to attend over all positions in the input sequence. This mimics the
typical encoder-decoder attention mechanisms in sequence-to-sequence models such as
[38, 2, 9].
• The encoder contains self-attention layers. In a self-attention layer all of the keys, values
and queries come from the same place, in this case, the output of the previous layer in the
encoder. Each position in the encoder can attend to all positions in the previous layer of the
encoder.
• Similarly, self-attention layers in the decoder allow each position in the decoder to attend to
all positions in the decoder up to and including that position. We need to prevent leftward
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c18" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations
for different layer types. n is the sequence length, d is the representation dimension, k is the kernel
size of convolutions and r the size of the neighborhood in restricted self-attention.
Layer Type Complexity per Layer Sequential Maximum Path Length
Operations
Self-Attention O(n2 · d) O(1) O(1)
Recurrent O(n · d2) O(n) O(n)
Convolutional O(k · n · d2) O(1) O(logk(n))
Self-Attention (restricted) O(r · n · d) O(1) O(n/r)
3.5 Positional Encoding
Since our model contains no recurrence and no convolution, in order for the model to make use of the
order of the sequence, we must inject some information about the relative or absolute position of the
tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c26" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models on the
English-to-German and English-to-French newstest2014 tests at a fraction of the training cost.
Model
BLEU Training Cost (FLOPs)
EN-DE EN-FR EN-DE EN-FR
ByteNet [18] 23.75
Deep-Att + PosUnk [39] 39.2 1.0 · 1020
GNMT + RL [38] 24.6 39.92 2.3 · 1019 1.4 · 1020
ConvS2S [9] 25.16 40.46 9.6 · 1018 1.5 · 1020
MoE [32] 26.03 40.56 2.0 · 1019 1.2 · 1020
Deep-Att + PosUnk Ensemble [39] 40.4 8.0 · 1020
GNMT + RL Ensemble [38] 26.30 41.16 1.8 · 1020 1.1 · 1021
ConvS2S Ensemble [9] 26.36 41.29 7.7 · 1019 1.2 · 1021
Transformer (base model) 27.3 38.1 3.3 · 1018
Transformer (big) 28.4 41.8 2.3 · 1019
Residual Dropout We apply dropout [33] to the output of each sub-layer, before it is added to the
sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
</chunk>
```
</details>

## r037 (g002, test)

**Q:** What BLEU score does the big Transformer reach on WMT 2014 English-to-German?

**Reference:** 28.4 BLEU, more than 2 BLEU above previous best results including ensembles.

**Answer:**

The big Transformer model reaches a BLEU score of 28.4 on the WMT 2014 English-to-German translation task, a new state-of-the-art at the time, outperforming previous best models (including ensembles) by more than 2.0 BLEU.
- The big Transformer achieves a BLEU score of 28.4 on WMT 2014 English-to-German.
- Table 2 lists the Transformer (big) EN-DE BLEU as 28.4.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c27" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
Label Smoothing During training, we employed label smoothing of value ϵls = 0.1 [36]. This
hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.
6 Results
6.1 Machine Translation
On the WMT 2014 English-to-German translation task, the big transformer model (Transformer (big)
in Table 2) outperforms the best previously reported models (including ensembles) by more than 2.0
BLEU, establishing a new state-of-the-art BLEU score of 28.4. The configuration of this model is
listed in the bottom line of Table 3. Training took 3.5 days on 8 P100 GPUs. Even our base model
surpasses all previously published models and ensembles, at a fraction of the training cost of any of
the competitive models.
On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0,
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c28" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
the competitive models.
On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0,
outperforming all of the previously published single models, at less than 1/4 the training cost of the
previous state-of-the-art model. The Transformer (big) model trained for English-to-French used
dropout rate Pdrop = 0.1, instead of 0.3.
For the base models, we used a single model obtained by averaging the last 5 checkpoints, which
were written at 10-minute intervals. For the big models, we averaged the last 20 checkpoints. We
used beam search with a beam size of 4 and length penalty α = 0.6 [38]. These hyperparameters
were chosen after experimentation on the development set. We set the maximum output length during
inference to input length + 50, but terminate early when possible [38].
Table 2 summarizes our results and compares our translation quality and training costs to other model
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c1" source="https://arxiv.org/pdf/1706.03762.pdf" page="1">
based solely on attention mechanisms, dispensing with recurrence and convolutions
entirely. Experiments on two machine translation tasks show these models to
be superior in quality while being more parallelizable and requiring significantly
less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-
to-German translation task, improving over the existing best results, including
ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task,
our model establishes a new single-model state-of-the-art BLEU score of 41.8 after
training for 3.5 days on eight GPUs, a small fraction of the training costs of the
best models from the literature. We show that the Transformer generalizes well to
other tasks by applying it successfully to English constituency parsing both with
large and limited training data.
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c26" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models on the
English-to-German and English-to-French newstest2014 tests at a fraction of the training cost.
Model
BLEU Training Cost (FLOPs)
EN-DE EN-FR EN-DE EN-FR
ByteNet [18] 23.75
Deep-Att + PosUnk [39] 39.2 1.0 · 1020
GNMT + RL [38] 24.6 39.92 2.3 · 1019 1.4 · 1020
ConvS2S [9] 25.16 40.46 9.6 · 1018 1.5 · 1020
MoE [32] 26.03 40.56 2.0 · 1019 1.2 · 1020
Deep-Att + PosUnk Ensemble [39] 40.4 8.0 · 1020
GNMT + RL Ensemble [38] 26.30 41.16 1.8 · 1020 1.1 · 1021
ConvS2S Ensemble [9] 26.36 41.29 7.7 · 1019 1.2 · 1021
Transformer (base model) 27.3 38.1 3.3 · 1018
Transformer (big) 28.4 41.8 2.3 · 1019
Residual Dropout We apply dropout [33] to the output of each sub-layer, before it is added to the
sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c24" source="https://arxiv.org/pdf/1706.03762.pdf" page="7">
5.1 Training Data and Batching
We trained on the standard WMT 2014 English-German dataset consisting of about 4.5 million
sentence pairs. Sentences were encoded using byte-pair encoding [3], which has a shared source-
target vocabulary of about 37000 tokens. For English-French, we used the significantly larger WMT
2014 English-French dataset consisting of 36M sentences and split tokens into a 32000 word-piece
vocabulary [38]. Sentence pairs were batched together by approximate sequence length. Each training
batch contained a set of sentence pairs containing approximately 25000 source tokens and 25000
target tokens.
5.2 Hardware and Schedule
We trained our models on one machine with 8 NVIDIA P100 GPUs. For our base models using
the hyperparameters described throughout the paper, each training step took about 0.4 seconds. We
trained the base models for a total of 100,000 steps or 12 hours. For our big models,(described on the
</chunk>
```
</details>

## r038 (g004, test)

**Q:** Why did the Transformer authors choose sinusoidal positional encodings over learned positional embeddings?

**Reference:** Both gave nearly identical results; sinusoids were chosen because they may let the model extrapolate to sequences longer than those seen in training.

**Answer:**

The authors chose sinusoidal positional encodings because they hypothesized it would let the model easily learn to attend by relative positions (for any fixed offset k, PE(pos+k) is a linear function of PE(pos)), and because it may allow the model to extrapolate to sequence lengths longer than those seen during training. They also observed that learned positional embeddings produced nearly identical results, so the choice was driven by the extrapolation rationale.
- The sinusoidal form was chosen because it lets the model learn to attend by relative positions.
- The sinusoidal version was preferred for its potential to extrapolate to longer sequences than seen in training.
- Learned positional embeddings produced nearly identical results, so the choice was not driven by performance differences.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c19" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
as the embeddings, so that the two can be summed. There are many choices of positional encodings,
learned and fixed [9].
In this work, we use sine and cosine functions of different frequencies:
P E(pos,2i) = sin(pos/100002i/dmodel )
P E(pos,2i+1) = cos(pos/100002i/dmodel )
where pos is the position and i is the dimension. That is, each dimension of the positional encoding
corresponds to a sinusoid. The wavelengths form a geometric progression from 2π to 10000 · 2π. We
chose this function because we hypothesized it would allow the model to easily learn to attend by
relative positions, since for any fixed offset k, P Epos+k can be represented as a linear function of
P Epos.
We also experimented with using learned positional embeddings [9] instead, and found that the two
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c32" source="https://arxiv.org/pdf/1706.03762.pdf" page="9">
sinusoidal positional encoding with learned positional embeddings [9], and observe nearly identical
results to the base model.
6.3 English Constituency Parsing
To evaluate if the Transformer can generalize to other tasks we performed experiments on English
constituency parsing. This task presents specific challenges: the output is subject to strong structural
constraints and is significantly longer than the input. Furthermore, RNN sequence-to-sequence
models have not been able to attain state-of-the-art results in small-data regimes [37].
We trained a 4-layer transformer with dmodel = 1024 on the Wall Street Journal (WSJ) portion of the
Penn Treebank [25], about 40K training sentences. We also trained it in a semi-supervised setting,
using the larger high-confidence and BerkleyParser corpora from with approximately 17M sentences
[37]. We used a vocabulary of 16K tokens for the WSJ only setting and a vocabulary of 32K tokens
for the semi-supervised setting.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c26" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models on the
English-to-German and English-to-French newstest2014 tests at a fraction of the training cost.
Model
BLEU Training Cost (FLOPs)
EN-DE EN-FR EN-DE EN-FR
ByteNet [18] 23.75
Deep-Att + PosUnk [39] 39.2 1.0 · 1020
GNMT + RL [38] 24.6 39.92 2.3 · 1019 1.4 · 1020
ConvS2S [9] 25.16 40.46 9.6 · 1018 1.5 · 1020
MoE [32] 26.03 40.56 2.0 · 1019 1.2 · 1020
Deep-Att + PosUnk Ensemble [39] 40.4 8.0 · 1020
GNMT + RL Ensemble [38] 26.30 41.16 1.8 · 1020 1.1 · 1021
ConvS2S Ensemble [9] 26.36 41.29 7.7 · 1019 1.2 · 1021
Transformer (base model) 27.3 38.1 3.3 · 1018
Transformer (big) 28.4 41.8 2.3 · 1019
Residual Dropout We apply dropout [33] to the output of each sub-layer, before it is added to the
sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c20" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
because it may allow the model to extrapolate to sequence lengths longer than the ones encountered
during training.
4 Why Self-Attention
In this section we compare various aspects of self-attention layers to the recurrent and convolu-
tional layers commonly used for mapping one variable-length sequence of symbol representations
(x1, ..., xn) to another sequence of equal length (z1, ..., zn), with xi, zi ∈ Rd, such as a hidden
layer in a typical sequence transduction encoder or decoder. Motivating our use of self-attention we
consider three desiderata.
One is the total computational complexity per layer. Another is the amount of computation that can
be parallelized, as measured by the minimum number of sequential operations required.
The third is the path length between long-range dependencies in the network. Learning long-range
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c18" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations
for different layer types. n is the sequence length, d is the representation dimension, k is the kernel
size of convolutions and r the size of the neighborhood in restricted self-attention.
Layer Type Complexity per Layer Sequential Maximum Path Length
Operations
Self-Attention O(n2 · d) O(1) O(1)
Recurrent O(n · d2) O(n) O(n)
Convolutional O(k · n · d2) O(1) O(logk(n))
Self-Attention (restricted) O(r · n · d) O(1) O(n/r)
3.5 Positional Encoding
Since our model contains no recurrence and no convolution, in order for the model to make use of the
order of the sequence, we must inject some information about the relative or absolute position of the
tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
</chunk>
```
</details>

## r039 (g010, test)

**Q:** What hardware was used to pre-train BERT and how long did it take?

**Reference:** BERT-base on 4 Cloud TPUs (16 chips), BERT-large on 16 Cloud TPUs (64 chips); each pre-training took 4 days.

**Answer:**

According to the BERT paper's appendix, pre-training was done on Google Cloud TPUs. BERTBASE used 4 Cloud TPUs in Pod configuration (16 TPU chips total), and BERTLARGE used 16 Cloud TPUs (64 TPU chips total). Each pre-training run took 4 days to complete.
- BERTBASE was pre-trained on 4 Cloud TPUs in Pod configuration (16 TPU chips total) and BERTLARGE on 16 Cloud TPUs (64 TPU chips total), with each pre-training taking 4 days to complete.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c68" source="https://arxiv.org/pdf/1810.04805.pdf" page="13">
training loss is the sum of the mean masked LM
likelihood and the mean next sentence prediction
likelihood.
Training of BERTBASE was performed on 4
Cloud TPUs in Pod conﬁguration (16 TPU chips
total).13 Training of BERTLARGE was performed
on 16 Cloud TPUs (64 TPU chips total). Each pre-
training took 4 days to complete.
Longer sequences are disproportionately expen-
sive because attention is quadratic to the sequence
length. To speed up pretraing in our experiments,
we pre-train the model with sequence length of
128 for 90% of the steps. Then, we train the rest
10% of the steps of sequence of 512 to learn the
positional embeddings.
A.3 Fine-tuning Procedure
For ﬁne-tuning, most model hyperparameters are
the same as in pre-training, with the exception of
the batch size, learning rate, and number of train-
ing epochs. The dropout probability was always
kept at 0.1. The optimal hyperparameter values
are task-speciﬁc, but we found the following range
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c72" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
• GPT used the same learning rate of 5e-5 for
all ﬁne-tuning experiments; BERT chooses a
task-speciﬁc ﬁne-tuning learning rate which
performs the best on the development set.
To isolate the effect of these differences, we per-
form ablation experiments in Section 5.1 which
demonstrate that the majority of the improvements
are in fact coming from the two pre-training tasks
and the bidirectionality they enable.
A.5 Illustrations of Fine-tuning on Different
Tasks
The illustration of ﬁne-tuning BERT on different
tasks can be seen in Figure 4. Our task-speciﬁc
models are formed by incorporating BERT with
one additional output layer, so a minimal num-
ber of parameters need to be learned from scratch.
Among the tasks, (a) and (b) are sequence-level
tasks while (c) and (d) are token-level tasks. In
the ﬁgure, E represents the input embedding, Ti
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c81" source="https://arxiv.org/pdf/1810.04805.pdf" page="16">
sent the probabilities of the speciﬁc strategies used
during MLM pre-training (BERT uses 80%, 10%,
10%). The right part of the paper represents the
Dev set results. For the feature-based approach,
we concatenate the last 4 layers of BERT as the
features, which was shown to be the best approach
in Section 5.3.
From the table it can be seen that ﬁne-tuning is
surprisingly robust to different masking strategies.
However, as expected, using only the MASK strat-
egy was problematic when applying the feature-
based approach to NER. Interestingly, using only
the RND strategy performs much worse than our
strategy as well.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c0" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
BERT: Pre-training of Deep Bidirectional Transformers for
Language Understanding
Jacob Devlin Ming-Wei Chang Kenton Lee Kristina Toutanova
Google AI Language
{jacobdevlin,mingweichang,kentonl,kristout}@google.com
Abstract
We introduce a new language representa-
tion model called BERT, which stands for
Bidirectional Encoder Representations from
Transformers. Unlike recent language repre-
sentation models (Peters et al., 2018a; Rad-
ford et al., 2018), BERT is designed to pre-
train deep bidirectional representations from
unlabeled text by jointly conditioning on both
left and right context in all layers. As a re-
sult, the pre-trained BERT model can be ﬁne-
tuned with just one additional output layer
to create state-of-the-art models for a wide
range of tasks, such as question answering and
language inference, without substantial task-
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
</chunk>
```
</details>

## r040 (g023, dev)

**Q:** How much does LoRA reduce VRAM and checkpoint size for GPT-3 175B?

**Reference:** Training VRAM from 1.2TB to 350GB, and checkpoint size from 350GB to 35MB (r = 4, query and value only).

**Answer:**

For the GPT-3 175B model, LoRA reduces training VRAM consumption from 1.2TB to 350GB (roughly a 3.4× reduction, consistent with “up to 2/3” reduction when r ≪ dmodel). With r = 4 and only the query and value projection matrices adapted, the checkpoint size is reduced by roughly 10,000×, from 350GB to 35MB. These savings come from not storing optimizer states for the frozen parameters and from storing only the small LoRA weights.
- LoRA reduces GPT-3 175B training VRAM from 1.2TB to 350GB, and reduces checkpoint size by ~10,000× (350GB to 35MB) when r=4 with only query and value projections adapted.
- The paper's abstract states LoRA can reduce GPU memory requirement by 3 times compared to GPT-3 175B fine-tuned with Adam.
- The VRAM savings arise because optimizer states for frozen parameters need not be stored.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c20" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
layers, LayerNorm layers, and biases to a future work.
Practical Beneﬁts and Limitations. The most signiﬁcant beneﬁt comes from the reduction in
memory and storage usage. For a large Transformer trained with Adam, we reduce that VRAM
usage by up to 2/3 if r ≪ dmodel as we do not need to store the optimizer states for the frozen
parameters. On GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to
350GB. With r = 4 and only the query and value projection matrices being adapted, the checkpoint
size is reduced by roughly 10,000× (from 350GB to 35MB)4. This allows us to train with signiﬁ-
cantly fewer GPUs and avoid I/O bottlenecks. Another beneﬁt is that we can switch between tasks
while deployed at a much lower cost by only swapping the LoRA weights as opposed to all the
parameters. This allows for the creation of many customized models that can be swapped in and out
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c21" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
during training on GPT-3 175B compared to full ﬁne-tuning5 as we do not need to calculate the
gradient for the vast majority of the parameters.
LoRA also has its limitations. For example, it is not straightforward to batch inputs to different tasks
with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate
additional inference latency. Though it is possible to not merge the weights and dynamically choose
the LoRA modules to use for samples in a batch for scenarios where latency is not critical.
5 EMPIRICAL EXPERIMENTS
We evaluate the downstream task performance of LoRA on RoBERTa (Liu et al., 2019), De-
BERTa (He et al., 2021), and GPT-2 (Radford et al., b), before scaling up to GPT-3 175B (Brown
et al., 2020). Our experiments cover a wide range of tasks, from natural language understanding
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c1" source="https://arxiv.org/pdf/2106.09685.pdf" page="1">
layer of the Transformer architecture, greatly reducing the number of trainable pa-
rameters for downstream tasks. Compared to GPT-3 175B ﬁne-tuned with Adam,
LoRA can reduce the number of trainable parameters by 10,000 times and the
GPU memory requirement by 3 times. LoRA performs on-par or better than ﬁne-
tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite hav-
ing fewer trainable parameters, a higher training throughput, and, unlike adapters,
no additional inference latency. We also provide an empirical investigation into
rank-deﬁciency in language model adaptation, which sheds light on the efﬁcacy of
LoRA. We release a package that facilitates the integration of LoRA with PyTorch
models and provide our implementations and model checkpoints for RoBERTa,
DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.
1 INTRODUCTION
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
h
𝐵 = 0
𝐴 = 𝒩(0, 𝜎2)
𝑑
𝑟
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
f(x)
𝑑
Figure 1: Our reparametriza-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c79" source="https://arxiv.org/pdf/2106.09685.pdf" page="18">
we tune learning rate, dropout probability, warm-up steps, and batch size. We use the same model
sequence length used by (He et al., 2021) to keep our comparison fair. Following He et al. (2021),
we initialize the LoRA modules to our best MNLI checkpoint when adapting to MRPC, RTE, and
STS-B, instead of the usual initialization; the pre-trained model stays frozen for all tasks. We report
the median over 5 random seeds; the result for each run is taken from the best epoch. See the
hyperparameters used in our runs in Table 10.
18
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c78" source="https://arxiv.org/pdf/2106.09685.pdf" page="18">
of training epochs, and batch size for LoRA. Following Liu et al. (2019), we initialize the LoRA
modules to our best MNLI checkpoint when adapting to MRPC, RTE, and STS-B, instead of the
usual initialization; the pre-trained model stays frozen for all tasks. We report the median over 5
random seeds; the result for each run is taken from the best epoch. For a fair comparison with the
setup in Houlsby et al. (2019) and Pfeiffer et al. (2021), we restrict the model sequence length to 128
and used a ﬁxed batch size for all tasks. Importantly, we start with the pre-trained RoBERTa large
model when adapting to MRPC, RTE, and STS-B, instead of a model already adapted to MNLI.
The runs with this restricted setup are marked with †. See the hyperparameters used in our runs
in Table 9.
D.2 DEBERTA
We again train using AdamW with a linear learning rate decay schedule. Following He et al. (2021),
we tune learning rate, dropout probability, warm-up steps, and batch size. We use the same model
</chunk>
```
</details>

## r041 (g008, dev)

**Q:** What are the sizes of BERT-base and BERT-large?

**Reference:** BERT-base: L=12, H=768, A=12, 110M parameters. BERT-large: L=24, H=1024, A=16, 340M parameters.

**Answer:**

BERT-base has L=12 layers, H=768 hidden size, A=12 self-attention heads, and 110M total parameters. BERT-large has L=24 layers, H=1024 hidden size, A=16 heads, and 340M total parameters. This is stated in the BERT paper (Devlin et al., 2019). A separate paper (LoRA / Hu et al., 2021) cites RoBERTa base as 125M and RoBERTa large as 355M, which are different models.
- BERT-base: L=12, H=768, A=12, 110M parameters. BERT-large: L=24, H=1024, A=16, 340M parameters.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c14" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
of Transformers has become common and our im-
plementation is almost identical to the original,
we will omit an exhaustive background descrip-
tion of the model architecture and refer readers to
Vaswani et al. (2017) as well as excellent guides
such as “The Annotated Transformer.”2
In this work, we denote the number of layers
(i.e., Transformer blocks) as L, the hidden size as
H, and the number of self-attention heads as A.3
We primarily report results on two model sizes:
BERTBASE (L=12, H=768, A=12, Total Param-
eters=110M) and BERTLARGE (L=24, H=1024,
A=16, Total Parameters=340M).
BERTBASE was chosen to have the same model
size as OpenAI GPT for comparison purposes.
Critically, however, the BERT Transformer uses
bidirectional self-attention, while the GPT Trans-
former uses constrained self-attention where every
token can only attend to context to its left.4
1https://github.com/tensorﬂow/tensor2tensor
2http://nlp.seas.harvard.edu/2018/04/03/attention.html
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c41" source="https://arxiv.org/pdf/1810.04805.pdf" page="8">
the pre-training tasks. It is also perhaps surpris-
ing that we are able to achieve such signiﬁcant
improvements on top of models which are al-
ready quite large relative to the existing literature.
For example, the largest Transformer explored in
Vaswani et al. (2017) is (L=6, H=1024, A=16)
with 100M parameters for the encoder, and the
largest Transformer we have found in the literature
is (L=64, H=512, A=2) with 235M parameters
(Al-Rfou et al., 2018). By contrast, BERTBASE
contains 110M parameters and BERTLARGE con-
tains 340M parameters.
It has long been known that increasing the
model size will lead to continual improvements
on large-scale tasks such as machine translation
and language modeling, which is demonstrated
by the LM perplexity of held-out training data
shown in Table 6. However, we believe that
this is the ﬁrst work to demonstrate convinc-
ingly that scaling to extreme model sizes also
leads to large improvements on very small scale
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c30" source="https://arxiv.org/pdf/2106.09685.pdf" page="7">
Challenge. For all metrics, higher is better. LoRA outperforms several baselines with comparable
or fewer trainable parameters. Conﬁdence intervals are shown for experiments we ran. * indicates
numbers published in prior works.
5.2 ROBERTA BASE/LARGE
RoBERTa (Liu et al., 2019) optimized the pre-training recipe originally proposed in BERT (Devlin
et al., 2019a) and boosted the latter’s task performance without introducing many more trainable
parameters. While RoBERTa has been overtaken by much larger models on NLP leaderboards
such as the GLUE benchmark (Wang et al., 2019) in recent years, it remains a competitive and
popular pre-trained model for its size among practitioners. We take the pre-trained RoBERTa base
(125M) and RoBERTa large (355M) from the HuggingFace Transformers library (Wolf et al., 2020)
and evaluate the performance of different efﬁcient adaptation approaches on tasks from the GLUE
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c72" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
• GPT used the same learning rate of 5e-5 for
all ﬁne-tuning experiments; BERT chooses a
task-speciﬁc ﬁne-tuning learning rate which
performs the best on the development set.
To isolate the effect of these differences, we per-
form ablation experiments in Section 5.1 which
demonstrate that the majority of the improvements
are in fact coming from the two pre-training tasks
and the bidirectionality they enable.
A.5 Illustrations of Fine-tuning on Different
Tasks
The illustration of ﬁne-tuning BERT on different
tasks can be seen in Figure 4. Our task-speciﬁc
models are formed by incorporating BERT with
one additional output layer, so a minimal num-
ber of parameters need to be learned from scratch.
Among the tasks, (a) and (b) are sequence-level
tasks while (c) and (d) are token-level tasks. In
the ﬁgure, E represents the input embedding, Ti
</chunk>
```
</details>

## r042 (g013, test)

**Q:** What is the difference between RAG-Sequence and RAG-Token?

**Reference:** RAG-Sequence uses the same retrieved document to generate the whole output; RAG-Token can use a different document for each target token.

**Answer:**

RAG-Sequence and RAG-Token are two variants of the RAG model that differ in how they marginalize over retrieved documents. RAG-Sequence uses the same retrieved document to generate the entire output sequence, treating it as a single latent variable marginalized over. RAG-Token, by contrast, can predict each target token based on a different retrieved document, allowing it to combine content from multiple documents. This difference also leads to different decoding strategies: RAG-Token can use a standard autoregressive beam decoder, while RAG-Sequence requires a different approach because its likelihood does not decompose into a conventional per-token product.
- The core distinction: RAG-Sequence uses the same retrieved document to predict every target token, while RAG-Token can use a different retrieved document for each target token.
- RAG-Sequence treats the retrieved document as a single latent variable marginalized via a top-K approximation to obtain the full sequence probability.
- Decoding differs: RAG-Token can be decoded with a standard autoregressive beam decoder, while RAG-Sequence's likelihood does not decompose into a conventional per-token product, requiring different decoding.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c28" source="https://arxiv.org/pdf/2005.11401.pdf" page="6">
BART generations (see §4.5).
4.3 Jeopardy Question Generation
Table 2 shows that RAG-Token performs better than RAG-Sequence on Jeopardy question generation,
with both models outperforming BART on Q-BLEU-1. 4 shows human evaluation results, over 452
pairs of generations from BART and RAG-Token. Evaluators indicated that BART was more factual
than RAG in only 7.1% of cases, while RAG was more factual in 42.7% of cases, and both RAG and
BART were factual in a further 17% of cases, clearly demonstrating the effectiveness of RAG on
the task over a state-of-the-art generation model. Evaluators also ﬁnd RAG generations to be more
speciﬁc by a large margin. Table 3 shows typical generations from each model.
Jeopardy questions often contain two separate pieces of information, and RAG-Token may perform
best because it can generate responses that combine content from several documents. Figure 2 shows
an example. When generating “Sun”, the posterior is high for document 2 which mentions “The
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c10" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
by θ that generates a current token based on a context of the previous i− 1 tokens y1:i−1, the original
input x and a retrieved passage z.
To train the retriever and generator end-to-end, we treat the retrieved document as a latent variable.
We propose two models that marginalize over the latent documents in different ways to produce a
distribution over generated text. In one approach, RAG-Sequence, the model uses the same document
to predict each target token. The second approach, RAG-Token, can predict each target token based
on a different document. In the following, we formally introduce both models and then describe the
pη and pθ components, as well as the training and decoding procedure.
2.1 Models
RAG-Sequence Model The RAG-Sequence model uses the same retrieved document to generate
the complete sequence. Technically, it treats the retrieved document as a single latent variable that
is marginalized to get the seq2seq probability p(y|x) via a top-K approximation. Concretely, the
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c38" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
Open-domain QA results for RAG-Sequence, but performance peaks for RAG-Token at 10 retrieved
documents. Figure 3 (right) shows that retrieving more documents leads to higher Rouge-L for
RAG-Token at the expense of Bleu-1, but the effect is less pronounced for RAG-Sequence.
10 20 30 40 50
KRetrievedDocs
39
40
41
42
43
44NQ Exact Match RAG-Tok
RAG-Seq
10 20 30 40 50
KRetrievedDocs
40
50
60
70
80NQ Answer Recall @ K
RAG-Tok
RAG-Seq
Fixed DPR
BM25
10 20 30 40 50
KRetrievedDocs
48
50
52
54
56Bleu-1 / Rouge-L score
RAG-Tok R-L
RAG-Tok B-1
RAG-Seq R-L
RAG-Seq B-1
Figure 3: Left: NQ performance as more documents are retrieved. Center: Retrieval recall perfor-
mance in NQ. Right: MS-MARCO Bleu-1 and Rouge-L as more documents are retrieved.
5 Related Work
Single-Task Retrieval Prior work has shown that retrieval improves performance across a variety of
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c37" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
RAG-Token 43.5 54.8 46.5 51.9 17.9 22.6 56.2 49.4 74.5 90.6RAG-Sequence 44.0 55.8 44.9 53.4 15.3 21.5 57.2 47.5
between these dates and use a template “Who is {position}?” (e.g. “Who is the President of Peru?”)
to query our NQ RAG model with each index. RAG answers 70% correctly using the 2016 index for
2016 world leaders and 68% using the 2018 index for 2018 world leaders. Accuracy with mismatched
indices is low (12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders).
This shows we can update RAG’s world knowledge by simply replacing its non-parametric memory.
Effect of Retrieving more documents Models are trained with either 5 or 10 retrieved latent
documents, and we do not observe signiﬁcant differences in performance between them. We have the
ﬂexibility to adjust the number of retrieved documents at test time, which can affect performance and
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c15" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
minimize the negative marginal log-likelihood of each target, ∑ j− log p(yj|xj) using stochastic
gradient descent with Adam [28]. Updating the document encoder BERTd during training is costly as
it requires the document index to be periodically updated as REALM does during pre-training [20].
We do not ﬁnd this step necessary for strong performance, and keep the document encoder (and
index) ﬁxed, only ﬁne-tuning the query encoder BERTq and the BART generator.
2.5 Decoding
At test time, RAG-Sequence and RAG-Token require different ways to approximate arg maxyp(y|x).
RAG-Token The RAG-Token model can be seen as a standard, autoregressive seq2seq genera-
tor with transition probability: p′ θ(yi|x,y1:i−1) = ∑ z∈top-k(p(·|x)) pη(zi|x)pθ(yi|x,zi,y1:i−1) To
decode, we can plug p′ θ(yi|x,y1:i−1) into a standard beam decoder.
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
</chunk>
```
</details>

## r043 (g001, dev)

**Q:** How many attention heads does the Transformer use, and what is the dimension of each head?

**Reference:** h = 8 parallel attention heads, each with d_k = d_v = d_model/h = 64.

**Answer:**

The Transformer uses 8 attention heads. For each head, the key and value dimensions are dk = dv = dmodel/h = 64.
- The Transformer uses h = 8 attention heads, each with dimension dk = dv = dmodel/h = 64.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c14" source="https://arxiv.org/pdf/1706.03762.pdf" page="5">
output values. These are concatenated and once again projected, resulting in the final values, as
depicted in Figure 2.
Multi-head attention allows the model to jointly attend to information from different representation
subspaces at different positions. With a single attention head, averaging inhibits this.
MultiHead(Q, K, V ) = Concat(head1, ..., headh)W O
where headi = Attention(QW Q i , KW K i , V W V i )
Where the projections are parameter matrices W Q i ∈ Rdmodel×dk , W K i ∈ Rdmodel×dk , W V i ∈ Rdmodel×dv
and W O ∈ Rhdv ×dmodel .
In this work we employ h = 8 parallel attention layers, or heads. For each of these we use
dk = dv = dmodel/h = 64. Due to the reduced dimension of each head, the total computational cost
is similar to that of single-head attention with full dimensionality.
3.2.3 Applications of Attention in our Model
The Transformer uses multi-head attention in three different ways:
</chunk>
```
</details>

## r044 (g017, test)

**Q:** What is index hot-swapping in RAG and why is it useful?

**Reference:** Replacing the non-parametric document index updates the model's knowledge at test time without retraining, unlike parametric-only models such as T5 or BART.

**Answer:**

Index hot-swapping is the ability of RAG (a non-parametric memory model) to update its knowledge at test time simply by replacing its non-parametric retrieval index, without any retraining. This is useful because parametric-only models like T5 or BART require further training to update their behavior as the world changes. The paper demonstrates this by comparing a RAG model using a December 2016 Wikipedia index against a December 2018 index on questions about world leaders; the model answered correctly ~70% with the matching-year index but only 4–12% with mismatched indices, showing that swapping the index updates the model’s world knowledge.
- Index hot-swapping lets RAG update knowledge at test time without retraining, unlike parametric-only models.
- The paper demonstrates hot-swapping by swapping a 2016 vs 2018 Wikipedia index on world-leader questions.
- Replacing the non-parametric index updates the model's world knowledge.
- Hot-swapping the retrieval index updates the model without retraining.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c35" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
heavily entity-centric and thus well-suited for word overlap-based retrieval. Differentiable retrieval
improves results on all other tasks, especially for Open-Domain QA, where it is crucial.
Index hot-swapping An advantage of non-parametric memory models like RAG is that knowledge
can be easily updated at test time. Parametric-only models like T5 or BART need further training to
update their behavior as the world changes. To demonstrate, we build an index using the DrQA [5]
Wikipedia dump from December 2016 and compare outputs from RAG using this index to the newer
index from our main results (December 2018). We prepare a list of 82 world leaders who had changed
7
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c37" source="https://arxiv.org/pdf/2005.11401.pdf" page="8">
RAG-Token 43.5 54.8 46.5 51.9 17.9 22.6 56.2 49.4 74.5 90.6RAG-Sequence 44.0 55.8 44.9 53.4 15.3 21.5 57.2 47.5
between these dates and use a template “Who is {position}?” (e.g. “Who is the President of Peru?”)
to query our NQ RAG model with each index. RAG answers 70% correctly using the 2016 index for
2016 world leaders and 68% using the 2018 index for 2018 world leaders. Accuracy with mismatched
indices is low (12% with the 2018 index and 2016 leaders, 4% with the 2016 index and 2018 leaders).
This shows we can update RAG’s world knowledge by simply replacing its non-parametric memory.
Effect of Retrieving more documents Models are trained with either 5 or 10 retrieved latent
documents, and we do not observe signiﬁcant differences in performance between them. We have the
ﬂexibility to adjust the number of retrieved documents at test time, which can affect performance and
runtime. Figure 3 (left) shows that retrieving more documents at test time monotonically improves
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c44" source="https://arxiv.org/pdf/2005.11401.pdf" page="9">
found that people prefer RAG’s generation over purely parametric BART, ﬁnding RAG more factual
and speciﬁc. We conducted an thorough investigation of the learned retrieval component, validating
its effectiveness, and we illustrated how the retrieval index can be hot-swapped to update the model
without requiring any retraining. In future work, it may be fruitful to investigate if the two components
can be jointly pre-trained from scratch, either with a denoising objective similar to BART or some
another objective. Our work opens up new research directions on how parametric and non-parametric
memories interact and how to most effectively combine them, showing promise in being applied to a
wide variety of NLP tasks.
9
</chunk>
```
</details>

## r045 (g011, dev)

**Q:** What GLUE score and SQuAD v1.1 Test F1 does BERT report?

**Reference:** GLUE score 80.5% (7.7 point absolute improvement) and SQuAD v1.1 Test F1 93.2.

**Answer:**

BERT reports a GLUE score of 80.5 (a 7.7% absolute improvement) and an SQuAD v1.1 Test F1 of 93.2 (a 1.5 point absolute improvement).
- BERT pushes the GLUE score to 80.5% (7.7% point absolute improvement).
- BERT achieves SQuAD v1.1 Test F1 of 93.2 (1.5 point absolute improvement).

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c29" source="https://arxiv.org/pdf/1810.04805.pdf" page="6">
tention masking. For the largest and most widely
reported GLUE task, MNLI, BERT obtains a 4.6%
absolute accuracy improvement. On the ofﬁcial
GLUE leaderboard10, BERTLARGE obtains a score
of 80.5, compared to OpenAI GPT, which obtains
72.8 as of the date of writing.
We ﬁnd that BERTLARGE signiﬁcantly outper-
forms BERTBASE across all tasks, especially those
with very little training data. The effect of model
size is explored more thoroughly in Section 5.2.
4.2 SQuAD v1.1
The Stanford Question Answering Dataset
(SQuAD v1.1) is a collection of 100k crowd-
sourced question/answer pairs (Rajpurkar et al.,
2016). Given a question and a passage from
9The GLUE data set distribution does not include the Test
labels, and we only made a single GLUE evaluation server
submission for each of BERTBASE and BERTLARGE.
10https://gluebenchmark.com/leaderboard
Wikipedia containing the answer, the task is to
predict the answer text span in the passage.
As shown in Figure 1, in the question answer-
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c1" source="https://arxiv.org/pdf/1810.04805.pdf" page="1">
speciﬁc architecture modiﬁcations.
BERT is conceptually simple and empirically
powerful. It obtains new state-of-the-art re-
sults on eleven natural language processing
tasks, including pushing the GLUE score to
80.5% (7.7% point absolute improvement),
MultiNLI accuracy to 86.7% (4.6% absolute
improvement), SQuAD v1.1 question answer-
ing Test F1 to 93.2 (1.5 point absolute im-
provement) and SQuAD v2.0 Test F1 to 83.1
(5.1 point absolute improvement).
1 Introduction
Language model pre-training has been shown to
be effective for improving many natural language
processing tasks (Dai and Le, 2015; Peters et al.,
2018a; Radford et al., 2018; Howard and Ruder,
2018). These include sentence-level tasks such as
natural language inference (Bowman et al., 2015;
Williams et al., 2018) and paraphrasing (Dolan
and Brockett, 2005), which aim to predict the re-
lationships between sentences by analyzing them
holistically, as well as token-level tasks such as
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c32" source="https://arxiv.org/pdf/1810.04805.pdf" page="7">
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human - - 82.3 91.2
#1 Ensemble - nlnet - - 86.0 91.7
#2 Ensemble - QANet - - 84.5 90.5
Published
BiDAF+ELMo (Single) - 85.6 - 85.8
R.M. Reader (Ensemble) 81.2 87.9 82.3 88.5
Ours
BERTBASE (Single) 80.8 88.5 - -
BERTLARGE (Single) 84.1 90.9 - -
BERTLARGE (Ensemble) 85.8 91.8 - -
BERTLARGE (Sgl.+TriviaQA) 84.2 91.1 85.1 91.8
BERTLARGE (Ens.+TriviaQA) 86.2 92.2 87.4 93.2
Table 2: SQuAD 1.1 results. The BERT ensemble
is 7x systems which use different pre-training check-
points and ﬁne-tuning seeds.
System Dev Test
EM F1 EM F1
Top Leaderboard Systems (Dec 10th, 2018)
Human 86.3 89.0 86.9 89.5
#1 Single - MIR-MRC (F-Net) - - 74.8 78.0
#2 Single - nlnet - - 74.2 77.1
Published
unet (Ensemble) - - 71.4 74.9
SLQA+ (Single) - 71.4 74.4
Ours
BERTLARGE (Single) 78.7 81.9 80.0 83.1
Table 3: SQuAD 2.0 results. We exclude entries that
use BERT as one of their components.
tuning data, we only lose 0.1-0.4 F1, still outper-
</chunk>
```
</details>

## r046 (g016, test)

**Q:** Which RAG components are updated during fine-tuning?

**Reference:** Only the query encoder and the BART generator; the document encoder and index stay fixed.

**Answer:**

During fine-tuning, only the query encoder (BERTq) and the BART generator are updated. The document encoder (BERTd) and the document index are kept fixed.
- Only the query encoder (BERTq) and the BART generator are fine-tuned, while the document encoder and index are kept fixed.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c15" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
minimize the negative marginal log-likelihood of each target, ∑ j− log p(yj|xj) using stochastic
gradient descent with Adam [28]. Updating the document encoder BERTd during training is costly as
it requires the document index to be periodically updated as REALM does during pre-training [20].
We do not ﬁnd this step necessary for strong performance, and keep the document encoder (and
index) ﬁxed, only ﬁne-tuning the query encoder BERTq and the BART generator.
2.5 Decoding
At test time, RAG-Sequence and RAG-Token require different ways to approximate arg maxyp(y|x).
RAG-Token The RAG-Token model can be seen as a standard, autoregressive seq2seq genera-
tor with transition probability: p′ θ(yi|x,y1:i−1) = ∑ z∈top-k(p(·|x)) pη(zi|x)pθ(yi|x,zi,y1:i−1) To
decode, we can plug p′ θ(yi|x,y1:i−1) into a standard beam decoder.
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c34" source="https://arxiv.org/pdf/2005.11401.pdf" page="7">
BART for Jeopardy question generation. Following recent work on diversity-promoting decoding
[33, 59, 39], we also investigate generation diversity by calculating the ratio of distinct ngrams to
total ngrams generated by different models. Table 5 shows that RAG-Sequence’s generations are
more diverse than RAG-Token’s, and both are signiﬁcantly more diverse than BART without needing
any diversity-promoting decoding.
Retrieval Ablations A key feature of RAG is learning to retrieve relevant information for the task.
To assess the effectiveness of the retrieval mechanism, we run ablations where we freeze the retriever
during training. As shown in Table 6, learned retrieval improves results for all tasks.
We compare RAG’s dense retriever to a word overlap-based BM25 retriever [53]. Here, we replace
RAG’s retriever with a ﬁxed BM25 system, and use BM25 retrieval scores as logits when calculating
p(z|x). Table 6 shows the results. For FEVER, BM25 performs best, perhaps since FEVER claims are
</chunk>
```
</details>

## r047 (g007, test)

**Q:** What corpora was BERT pre-trained on?

**Reference:** BooksCorpus (800M words) and English Wikipedia (2,500M words, text passages only).

**Answer:**

According to the provided source, BERT was pre-trained on the BooksCorpus (800M words) and Wikipedia (2,500M words).
- BERT was pre-trained on BooksCorpus (800M words) and Wikipedia (2,500M words).

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c71" source="https://arxiv.org/pdf/1810.04805.pdf" page="14">
method to BERT is OpenAI GPT, which trains a
left-to-right Transformer LM on a large text cor-
pus. In fact, many of the design decisions in BERT
were intentionally made to make it as close to
GPT as possible so that the two methods could be
minimally compared. The core argument of this
work is that the bi-directionality and the two pre-
training tasks presented in Section 3.1 account for
the majority of the empirical improvements, but
we do note that there are several other differences
between how BERT and GPT were trained:
• GPT is trained on the BooksCorpus (800M
words); BERT is trained on the BooksCor-
pus (800M words) and Wikipedia (2,500M
words).
• GPT uses a sentence separator ([SEP]) and
classiﬁer token ([CLS]) which are only in-
troduced at ﬁne-tuning time; BERT learns
[SEP], [CLS] and sentence A/B embed-
dings during pre-training.
• GPT was trained for 1M steps with a batch
size of 32,000 words; BERT was trained for
1M steps with a batch size of 128,000 words.
</chunk>
```
</details>

## r048 (g022, test)

**Q:** Which attention weight matrices does LoRA adapt in most experiments, and which choice performed best?

**Reference:** W_q and W_v; adapting both gave the best overall performance for a fixed parameter budget.

**Answer:**

In most experiments the authors apply LoRA to the Wq and Wv attention weight matrices. In the ablation study (Table 5, GPT-3, 18M trainable parameters), adapting both Wq and Wv gave the best overall performance on both WikiSQL and MultiNLI, outperforming adapting a single matrix with a larger rank.
- In most experiments, LoRA is applied to Wq and Wv.
- Adapting both Wq and Wv performed best overall in the ablation study.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c43" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
to maximize downstream performance? 2) Is the “optimal” adaptation matrix ∆W really rank-
deﬁcient? If so, what is a good rank to use in practice? 3) What is the connection between ∆W and
W ? Does ∆W highly correlate with W ? How large is ∆W comparing to W ?
We believe that our answers to question (2) and (3) shed light on the fundamental principles of using
pre-trained language models for downstream tasks, which is a critical topic in NLP.
7.1 WHICH WEIGHT MATRICES IN TRANSFORMER SHOULD WE APPLY LORA TO?
Given a limited parameter budget, which types of weights should we adapt with LoRA to obtain
the best performance on downstream tasks? As mentioned in Section 4.2, we only consider weight
matrices in the self-attention module. We set a parameter budget of 18M (roughly 35MB if stored
in FP16) on GPT-3 175B, which corresponds to r = 8 if we adapt one type of attention weights or
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c44" source="https://arxiv.org/pdf/2106.09685.pdf" page="10">
r = 4 if we adapt two types, for all 96 layers. The result is presented in Table 5.
# of Trainable Parameters = 18M
Weight Type Wq Wk Wv Wo Wq,Wk Wq,Wv Wq,Wk,Wv,Wo
Rank r 8 8 8 8 4 4 2
WikiSQL (±0.5%) 70.4 70.0 73.0 73.2 71.4 73.7 73.7
MultiNLI (±0.1%) 91.0 90.8 91.0 91.3 91.3 91.3 91.7
Table 5: Validation accuracy on WikiSQL and MultiNLI after applying LoRA to different types of
attention weights in GPT-3, given the same number of trainable parameters. Adapting both Wq and
Wv gives the best performance overall. We ﬁnd the standard deviation across random seeds to be
consistent for a given dataset, which we report in the ﬁrst column.
Note that putting all the parameters in ∆Wq or ∆Wk results in signiﬁcantly lower performance,
while adapting both Wq and Wv yields the best result. This suggests that even a rank of four
captures enough information in ∆W such that it is preferable to adapt more weight matrices than
adapting a single type of weights with a larger rank.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c19" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
guarantees that we do not introduce any additional latency during inference compared to a ﬁne-tuned
model by construction.
4.2 APPLYING LORA TO TRANSFORMER
In principle, we can apply LoRA to any subset of weight matrices in a neural network to reduce the
number of trainable parameters. In the Transformer architecture, there are four weight matrices in
the self-attention module (Wq,Wk,Wv,Wo) and two in the MLP module. We treat Wq (or Wk, Wv)
as a single matrix of dimension dmodel×dmodel, even though the output dimension is usually sliced
into attention heads. We limit our study to only adapting the attention weights for downstream
tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity
and parameter-efﬁciency.We further study the effect on adapting different types of attention weight
matrices in a Transformer in Section 7.1. We leave the empirical investigation of adapting the MLP
layers, LayerNorm layers, and biases to a future work.
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c28" source="https://arxiv.org/pdf/2106.09685.pdf" page="6">
is very similar to another deign proposed in Pfeiffer et al. (2021), which we call AdapterP. We also
include another baseline call AdapterDrop (R¨uckl´e et al., 2020) which drops some adapter layers for
greater efﬁciency (AdapterD). We cite numbers from prior works whenever possible to maximize
the number of baselines we compare with; they are in rows with an asterisk (*) in the ﬁrst column.
In all cases, we have |Θ| = ˆLAdpt×(2×dmodel×r +r +dmodel)+2× ˆLLN×dmodel where ˆLAdpt
is the number of adapter layers and ˆLLN the number of trainable LayerNorms (e.g., in AdapterL).
LoRA adds trainable pairs of rank decomposition matrices in parallel to existing weight matrices.
As mentioned in Section 4.2, we only apply LoRA to Wq and Wv in most experiments for simplicity.
The number of trainable parameters is determined by the rank r and the shape of the original weights:
|Θ| = 2 × ˆLLoRA×dmodel×r, where ˆLLoRA is the number of weight matrices we apply LoRA to.
6
</chunk>
```
</details>

## r049 (g014, dev)

**Q:** Which retriever and generator does RAG use?

**Reference:** A DPR bi-encoder retriever (BERT-base document and query encoders) and a BART-large seq2seq generator.

**Answer:**

According to the source, RAG uses the Dense Passage Retriever (DPR) as its retriever and the seq2seq model BART as its generator. The retriever provides latent documents conditioned on the input, and the BART generator conditions on these documents together with the input to produce the output.
- RAG uses the Dense Passage Retriever (DPR) as the retriever and the BART seq2seq model as the generator.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c6" source="https://arxiv.org/pdf/2005.11401.pdf" page="2">
retriever (Dense Passage Retriever [26], henceforth DPR) provides latent documents conditioned on
the input, and the seq2seq model (BART [32]) then conditions on these latent documents together with
the input to generate the output. We marginalize the latent documents with a top-K approximation,
either on a per-output basis (assuming the same document is responsible for all tokens) or a per-token
basis (where different documents are responsible for different tokens). Like T5 [51] or BART, RAG
can be ﬁne-tuned on any seq2seq task, whereby both the generator and retriever are jointly learned.
There has been extensive previous work proposing architectures to enrich systems with non-parametric
memory which are trained from scratch for speciﬁc tasks, e.g. memory networks [64, 55], stack-
augmented networks [25] and memory layers [30]. In contrast, we explore a setting where both
parametric and non-parametric memory components are pre-trained and pre-loaded with extensive
</chunk>
```
</details>

## r050 (g019, dev)

**Q:** By how much does LoRA reduce trainable parameters and GPU memory compared to fine-tuning GPT-3 175B?

**Reference:** Trainable parameters by 10,000 times and GPU memory by 3 times.

**Answer:**

Compared to fine-tuning GPT-3 175B with Adam, LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times.
- LoRA reduces trainable parameters by 10,000x and GPU memory by 3x compared to fine-tuning GPT-3 175B with Adam.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c1" source="https://arxiv.org/pdf/2106.09685.pdf" page="1">
layer of the Transformer architecture, greatly reducing the number of trainable pa-
rameters for downstream tasks. Compared to GPT-3 175B ﬁne-tuned with Adam,
LoRA can reduce the number of trainable parameters by 10,000 times and the
GPU memory requirement by 3 times. LoRA performs on-par or better than ﬁne-
tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite hav-
ing fewer trainable parameters, a higher training throughput, and, unlike adapters,
no additional inference latency. We also provide an empirical investigation into
rank-deﬁciency in language model adaptation, which sheds light on the efﬁcacy of
LoRA. We release a package that facilitates the integration of LoRA with PyTorch
models and provide our implementations and model checkpoints for RoBERTa,
DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.
1 INTRODUCTION
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
h
𝐵 = 0
𝐴 = 𝒩(0, 𝜎2)
𝑑
𝑟
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
f(x)
𝑑
Figure 1: Our reparametriza-
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c21" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
during training on GPT-3 175B compared to full ﬁne-tuning5 as we do not need to calculate the
gradient for the vast majority of the parameters.
LoRA also has its limitations. For example, it is not straightforward to batch inputs to different tasks
with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate
additional inference latency. Though it is possible to not merge the weights and dynamically choose
the LoRA modules to use for samples in a batch for scenarios where latency is not critical.
5 EMPIRICAL EXPERIMENTS
We evaluate the downstream task performance of LoRA on RoBERTa (Liu et al., 2019), De-
BERTa (He et al., 2021), and GPT-2 (Radford et al., b), before scaling up to GPT-3 175B (Brown
et al., 2020). Our experiments cover a wide range of tasks, from natural language understanding
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c5" source="https://arxiv.org/pdf/2106.09685.pdf" page="2">
adaptation instead, while keeping the pre-trained weights frozen, as shown in Figure 1. Using GPT-3
175B as an example, we show that a very low rank (i.e., r in Figure 1 can be one or two) sufﬁces even
when the full rank (i.e., d) is as high as 12,288, making LoRA both storage- and compute-efﬁcient.
LoRA possesses several key advantages.
• A pre-trained model can be shared and used to build many small LoRA modules for dif-
ferent tasks. We can freeze the shared model and efﬁciently switch tasks by replacing the
matrices A and B in Figure 1, reducing the storage requirement and task-switching over-
head signiﬁcantly.
• LoRA makes training more efﬁcient and lowers the hardware barrier to entry by up to 3
times when using adaptive optimizers since we do not need to calculate the gradients or
maintain the optimizer states for most parameters. Instead, we only optimize the injected,
much smaller low-rank matrices.
</chunk>
```
</details>

## r051 (g005, dev)

**Q:** How many layers are in the Transformer's encoder and decoder stacks?

**Reference:** Both the encoder and the decoder are stacks of N = 6 identical layers.

**Answer:**

Both the encoder and decoder stacks in the Transformer model are each composed of N = 6 identical layers, as described in the "Attention Is All You Need" paper.
- The encoder stack consists of N = 6 identical layers.
- The decoder stack also consists of N = 6 identical layers.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c9" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
Figure 1: The Transformer - model architecture.
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully
connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1,
respectively.
3.1 Encoder and Decoder Stacks
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two
sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-
wise fully connected feed-forward network. We employ a residual connection [11] around each of
the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is
LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer
itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding
layers, produce outputs of dimension dmodel = 512.
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c10" source="https://arxiv.org/pdf/1706.03762.pdf" page="3">
layers, produce outputs of dimension dmodel = 512.
Decoder: The decoder is also composed of a stack of N = 6 identical layers. In addition to the two
sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head
attention over the output of the encoder stack. Similar to the encoder, we employ residual connections
around each of the sub-layers, followed by layer normalization. We also modify the self-attention
sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This
masking, combined with fact that the output embeddings are offset by one position, ensures that the
predictions for position i can depend only on the known outputs at positions less than i.
3.2 Attention
An attention function can be described as mapping a query and a set of key-value pairs to an output,
where the query, keys, values, and output are all vectors. The output is computed as a weighted sum
3
</chunk>
```
</details>

## r052 (g002, test)

**Q:** What BLEU score does the big Transformer reach on WMT 2014 English-to-German?

**Reference:** 28.4 BLEU, more than 2 BLEU above previous best results including ensembles.

**Answer:**

The big Transformer reaches a BLEU score of 28.4 on the WMT 2014 English-to-German translation task, a new state-of-the-art at the time that outperforms previous best models (including ensembles) by more than 2.0 BLEU.
- The big Transformer achieves a BLEU score of 28.4 on WMT 2014 English-to-German, setting a new state-of-the-art.
- Table 2 lists the Transformer (big) EN-DE BLEU score as 28.4.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c27" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
Label Smoothing During training, we employed label smoothing of value ϵls = 0.1 [36]. This
hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.
6 Results
6.1 Machine Translation
On the WMT 2014 English-to-German translation task, the big transformer model (Transformer (big)
in Table 2) outperforms the best previously reported models (including ensembles) by more than 2.0
BLEU, establishing a new state-of-the-art BLEU score of 28.4. The configuration of this model is
listed in the bottom line of Table 3. Training took 3.5 days on 8 P100 GPUs. Even our base model
surpasses all previously published models and ensembles, at a fraction of the training cost of any of
the competitive models.
On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0,
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c1" source="https://arxiv.org/pdf/1706.03762.pdf" page="1">
based solely on attention mechanisms, dispensing with recurrence and convolutions
entirely. Experiments on two machine translation tasks show these models to
be superior in quality while being more parallelizable and requiring significantly
less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-
to-German translation task, improving over the existing best results, including
ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task,
our model establishes a new single-model state-of-the-art BLEU score of 41.8 after
training for 3.5 days on eight GPUs, a small fraction of the training costs of the
best models from the literature. We show that the Transformer generalizes well to
other tasks by applying it successfully to English constituency parsing both with
large and limited training data.
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c26" source="https://arxiv.org/pdf/1706.03762.pdf" page="8">
Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models on the
English-to-German and English-to-French newstest2014 tests at a fraction of the training cost.
Model
BLEU Training Cost (FLOPs)
EN-DE EN-FR EN-DE EN-FR
ByteNet [18] 23.75
Deep-Att + PosUnk [39] 39.2 1.0 · 1020
GNMT + RL [38] 24.6 39.92 2.3 · 1019 1.4 · 1020
ConvS2S [9] 25.16 40.46 9.6 · 1018 1.5 · 1020
MoE [32] 26.03 40.56 2.0 · 1019 1.2 · 1020
Deep-Att + PosUnk Ensemble [39] 40.4 8.0 · 1020
GNMT + RL Ensemble [38] 26.30 41.16 1.8 · 1020 1.1 · 1021
ConvS2S Ensemble [9] 26.36 41.29 7.7 · 1019 1.2 · 1021
Transformer (base model) 27.3 38.1 3.3 · 1018
Transformer (big) 28.4 41.8 2.3 · 1019
Residual Dropout We apply dropout [33] to the output of each sub-layer, before it is added to the
sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the
positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of
Pdrop = 0.1.
</chunk>
```
</details>

## r053 (g004, test)

**Q:** Why did the Transformer authors choose sinusoidal positional encodings over learned positional embeddings?

**Reference:** Both gave nearly identical results; sinusoids were chosen because they may let the model extrapolate to sequences longer than those seen in training.

**Answer:**

The Transformer authors chose sinusoidal (fixed) positional encodings over learned positional embeddings primarily because the sinusoidal version may allow the model to extrapolate to sequence lengths longer than those encountered during training. They noted that both approaches produced nearly identical results in their experiments, so the decision was driven by the extrapolation property rather than raw performance.
- The authors chose sinusoidal positional encodings because they may allow the model to extrapolate to sequence lengths longer than those seen during training.

<details><summary>context</summary>

```
<chunk chunk_id="e71c15f4b5df3c16_c19" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel
as the embeddings, so that the two can be summed. There are many choices of positional encodings,
learned and fixed [9].
In this work, we use sine and cosine functions of different frequencies:
P E(pos,2i) = sin(pos/100002i/dmodel )
P E(pos,2i+1) = cos(pos/100002i/dmodel )
where pos is the position and i is the dimension. That is, each dimension of the positional encoding
corresponds to a sinusoid. The wavelengths form a geometric progression from 2π to 10000 · 2π. We
chose this function because we hypothesized it would allow the model to easily learn to attend by
relative positions, since for any fixed offset k, P Epos+k can be represented as a linear function of
P Epos.
We also experimented with using learned positional embeddings [9] instead, and found that the two
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
</chunk>

<chunk chunk_id="e71c15f4b5df3c16_c20" source="https://arxiv.org/pdf/1706.03762.pdf" page="6">
versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version
because it may allow the model to extrapolate to sequence lengths longer than the ones encountered
during training.
4 Why Self-Attention
In this section we compare various aspects of self-attention layers to the recurrent and convolu-
tional layers commonly used for mapping one variable-length sequence of symbol representations
(x1, ..., xn) to another sequence of equal length (z1, ..., zn), with xi, zi ∈ Rd, such as a hidden
layer in a typical sequence transduction encoder or decoder. Motivating our use of self-attention we
consider three desiderata.
One is the total computational complexity per layer. Another is the amount of computation that can
be parallelized, as measured by the minimum number of sequential operations required.
The third is the path length between long-range dependencies in the network. Learning long-range
</chunk>
```
</details>

## r054 (g010, test)

**Q:** What hardware was used to pre-train BERT and how long did it take?

**Reference:** BERT-base on 4 Cloud TPUs (16 chips), BERT-large on 16 Cloud TPUs (64 chips); each pre-training took 4 days.

**Answer:**

BERT was pre-trained on Cloud TPUs. BERTBASE was trained on 4 Cloud TPUs in Pod configuration (16 TPU chips total), while BERTLARGE was trained on 16 Cloud TPUs (64 TPU chips total). Each pre-training run took 4 days to complete.
- BERTBASE was pre-trained on 4 Cloud TPUs (16 TPU chips) and BERTLARGE on 16 Cloud TPUs (64 TPU chips); each pre-training took 4 days.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c68" source="https://arxiv.org/pdf/1810.04805.pdf" page="13">
training loss is the sum of the mean masked LM
likelihood and the mean next sentence prediction
likelihood.
Training of BERTBASE was performed on 4
Cloud TPUs in Pod conﬁguration (16 TPU chips
total).13 Training of BERTLARGE was performed
on 16 Cloud TPUs (64 TPU chips total). Each pre-
training took 4 days to complete.
Longer sequences are disproportionately expen-
sive because attention is quadratic to the sequence
length. To speed up pretraing in our experiments,
we pre-train the model with sequence length of
128 for 90% of the steps. Then, we train the rest
10% of the steps of sequence of 512 to learn the
positional embeddings.
A.3 Fine-tuning Procedure
For ﬁne-tuning, most model hyperparameters are
the same as in pre-training, with the exception of
the batch size, learning rate, and number of train-
ing epochs. The dropout probability was always
kept at 0.1. The optimal hyperparameter values
are task-speciﬁc, but we found the following range
</chunk>
```
</details>

## r055 (g023, dev)

**Q:** How much does LoRA reduce VRAM and checkpoint size for GPT-3 175B?

**Reference:** Training VRAM from 1.2TB to 350GB, and checkpoint size from 350GB to 35MB (r = 4, query and value only).

**Answer:**

For GPT-3 175B, LoRA reduces VRAM memory consumption during training from 1.2TB to 350GB (about a 2/3 reduction, or ~3.4x). With rank r=4 and only the query and value projection matrices adapted, the checkpoint size is reduced by roughly 10,000×, from 350GB to 35MB.
- LoRA reduces GPT-3 175B VRAM consumption during training from 1.2TB to 350GB.
- With r=4 and only query/value projections adapted, checkpoint size is reduced ~10,000×, from 350GB to 35MB.

<details><summary>context</summary>

```
<chunk chunk_id="0e02fc1c91441c69_c20" source="https://arxiv.org/pdf/2106.09685.pdf" page="5">
layers, LayerNorm layers, and biases to a future work.
Practical Beneﬁts and Limitations. The most signiﬁcant beneﬁt comes from the reduction in
memory and storage usage. For a large Transformer trained with Adam, we reduce that VRAM
usage by up to 2/3 if r ≪ dmodel as we do not need to store the optimizer states for the frozen
parameters. On GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to
350GB. With r = 4 and only the query and value projection matrices being adapted, the checkpoint
size is reduced by roughly 10,000× (from 350GB to 35MB)4. This allows us to train with signiﬁ-
cantly fewer GPUs and avoid I/O bottlenecks. Another beneﬁt is that we can switch between tasks
while deployed at a much lower cost by only swapping the LoRA weights as opposed to all the
parameters. This allows for the creation of many customized models that can be swapped in and out
on the ﬂy on machines that store the pre-trained weights in VRAM. We also observe a 25% speedup
</chunk>

<chunk chunk_id="0e02fc1c91441c69_c1" source="https://arxiv.org/pdf/2106.09685.pdf" page="1">
layer of the Transformer architecture, greatly reducing the number of trainable pa-
rameters for downstream tasks. Compared to GPT-3 175B ﬁne-tuned with Adam,
LoRA can reduce the number of trainable parameters by 10,000 times and the
GPU memory requirement by 3 times. LoRA performs on-par or better than ﬁne-
tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3, despite hav-
ing fewer trainable parameters, a higher training throughput, and, unlike adapters,
no additional inference latency. We also provide an empirical investigation into
rank-deﬁciency in language model adaptation, which sheds light on the efﬁcacy of
LoRA. We release a package that facilitates the integration of LoRA with PyTorch
models and provide our implementations and model checkpoints for RoBERTa,
DeBERTa, and GPT-2 at https://github.com/microsoft/LoRA.
1 INTRODUCTION
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
h
𝐵 = 0
𝐴 = 𝒩(0, 𝜎2)
𝑑
𝑟
Pretrained 
Weights
𝑊 ∈ ℝ𝑑×𝑑
x
f(x)
𝑑
Figure 1: Our reparametriza-
</chunk>
```
</details>

## r056 (g008, dev)

**Q:** What are the sizes of BERT-base and BERT-large?

**Reference:** BERT-base: L=12, H=768, A=12, 110M parameters. BERT-large: L=24, H=1024, A=16, 340M parameters.

**Answer:**

Both model sizes are explicitly given in the paper: BERTBASE has L=12 layers, H=768 hidden size, A=12 attention heads, and 110M total parameters; BERTLARGE has L=24 layers, H=1024 hidden size, A=16 attention heads, and 340M total parameters.
- BERTBASE has L=12, H=768, A=12, 110M parameters; BERTLARGE has L=24, H=1024, A=16, 340M parameters.

<details><summary>context</summary>

```
<chunk chunk_id="83ce16b35c8274a3_c14" source="https://arxiv.org/pdf/1810.04805.pdf" page="3">
of Transformers has become common and our im-
plementation is almost identical to the original,
we will omit an exhaustive background descrip-
tion of the model architecture and refer readers to
Vaswani et al. (2017) as well as excellent guides
such as “The Annotated Transformer.”2
In this work, we denote the number of layers
(i.e., Transformer blocks) as L, the hidden size as
H, and the number of self-attention heads as A.3
We primarily report results on two model sizes:
BERTBASE (L=12, H=768, A=12, Total Param-
eters=110M) and BERTLARGE (L=24, H=1024,
A=16, Total Parameters=340M).
BERTBASE was chosen to have the same model
size as OpenAI GPT for comparison purposes.
Critically, however, the BERT Transformer uses
bidirectional self-attention, while the GPT Trans-
former uses constrained self-attention where every
token can only attend to context to its left.4
1https://github.com/tensorﬂow/tensor2tensor
2http://nlp.seas.harvard.edu/2018/04/03/attention.html
</chunk>

<chunk chunk_id="83ce16b35c8274a3_c41" source="https://arxiv.org/pdf/1810.04805.pdf" page="8">
the pre-training tasks. It is also perhaps surpris-
ing that we are able to achieve such signiﬁcant
improvements on top of models which are al-
ready quite large relative to the existing literature.
For example, the largest Transformer explored in
Vaswani et al. (2017) is (L=6, H=1024, A=16)
with 100M parameters for the encoder, and the
largest Transformer we have found in the literature
is (L=64, H=512, A=2) with 235M parameters
(Al-Rfou et al., 2018). By contrast, BERTBASE
contains 110M parameters and BERTLARGE con-
tains 340M parameters.
It has long been known that increasing the
model size will lead to continual improvements
on large-scale tasks such as machine translation
and language modeling, which is demonstrated
by the LM perplexity of held-out training data
shown in Table 6. However, we believe that
this is the ﬁrst work to demonstrate convinc-
ingly that scaling to extreme model sizes also
leads to large improvements on very small scale
</chunk>
```
</details>

## r057 (g013, test)

**Q:** What is the difference between RAG-Sequence and RAG-Token?

**Reference:** RAG-Sequence uses the same retrieved document to generate the whole output; RAG-Token can use a different document for each target token.

**Answer:**

RAG-Sequence and RAG-Token are two models that marginalize over retrieved documents (treated as latent variables) in different ways. RAG-Sequence uses the same retrieved document to predict the complete target sequence (i.e., each target token), treating the document as a single latent variable marginalized via a top-K approximation. In contrast, RAG-Token can predict each target token based on a different document, making it behave like a standard autoregressive seq2seq generator whose transition probability sums over top-k documents per token.
- RAG-Sequence uses the same retrieved document to predict each target token, while RAG-Token can predict each target token based on a different document.
- RAG-Sequence treats the retrieved document as a single latent variable marginalized via a top-K approximation to generate the complete sequence.
- RAG-Token acts like a standard autoregressive seq2seq generator, summing over top-k documents per token in its transition probability.

<details><summary>context</summary>

```
<chunk chunk_id="f2d71d908d6f8f3c_c10" source="https://arxiv.org/pdf/2005.11401.pdf" page="3">
by θ that generates a current token based on a context of the previous i− 1 tokens y1:i−1, the original
input x and a retrieved passage z.
To train the retriever and generator end-to-end, we treat the retrieved document as a latent variable.
We propose two models that marginalize over the latent documents in different ways to produce a
distribution over generated text. In one approach, RAG-Sequence, the model uses the same document
to predict each target token. The second approach, RAG-Token, can predict each target token based
on a different document. In the following, we formally introduce both models and then describe the
pη and pθ components, as well as the training and decoding procedure.
2.1 Models
RAG-Sequence Model The RAG-Sequence model uses the same retrieved document to generate
the complete sequence. Technically, it treats the retrieved document as a single latent variable that
is marginalized to get the seq2seq probability p(y|x) via a top-K approximation. Concretely, the
</chunk>

<chunk chunk_id="f2d71d908d6f8f3c_c15" source="https://arxiv.org/pdf/2005.11401.pdf" page="4">
minimize the negative marginal log-likelihood of each target, ∑ j− log p(yj|xj) using stochastic
gradient descent with Adam [28]. Updating the document encoder BERTd during training is costly as
it requires the document index to be periodically updated as REALM does during pre-training [20].
We do not ﬁnd this step necessary for strong performance, and keep the document encoder (and
index) ﬁxed, only ﬁne-tuning the query encoder BERTq and the BART generator.
2.5 Decoding
At test time, RAG-Sequence and RAG-Token require different ways to approximate arg maxyp(y|x).
RAG-Token The RAG-Token model can be seen as a standard, autoregressive seq2seq genera-
tor with transition probability: p′ θ(yi|x,y1:i−1) = ∑ z∈top-k(p(·|x)) pη(zi|x)pθ(yi|x,zi,y1:i−1) To
decode, we can plug p′ θ(yi|x,y1:i−1) into a standard beam decoder.
RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-
</chunk>
```
</details>
