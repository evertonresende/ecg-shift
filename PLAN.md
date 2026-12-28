# Plano de Execução Consolidado (`ecg-shift`)

> Plano revisado por Gemini Neon xhigh + Claude Opus 5.5 high, consolidando o desenho
> híbrido aprovado para as Entregas A e B.
>
> **Aviso:** benchmark de pesquisa e engenharia apenas. Não é dispositivo médico e
> não se destina a uso clínico.

## 1. Visão Geral

O projeto investiga dois problemas complementares em ECG de 12 derivações:

1. **Entrega A (Core Científico, 100% CC BY 4.0):** separar shift de política de
   rotulagem de shift de sinal entre hospitais e comparar métodos de adaptação sob
   orçamentos estritos e honestos de rótulos no alvo.
2. **Entrega B (Engenharia de Armazenamento `wfdb` v7 FLAC `#1090`):** validar
   roundtrip bit-exact, compressão e throughput do formato `516` do `wfdb` em escala
   real (`PTB-XL` + recorte de 5.000 sujeitos do `MIMIC-IV-ECG`).

---

## 2. Entrega A: Core Científico (100% CC BY 4.0)

### 2.1 Coortes e Particionamento

Todos os dados usados em treino, calibração, adaptação e avaliação primária são
CC BY 4.0:

- **Fonte (`PTB-XL`):**
  - Treino: folds 1 a 8 (`strat_fold` 1..8)
  - Validação: fold 9
  - Teste in-domain: fold 10
- **Alvo de desenvolvimento (`Chapman-Ningbo`):**
  - Usado para todo o desenvolvimento, escolha de hiperparâmetros e validação da
    escada de adaptação.
  - Observação metodológica explícita: `Chapman-Ningbo` é *SSL-seen* para o
    `ECG-JEPA` e *unseen* para a CNN treinada do zero (`xresnet1d101`). Esse contraste
    faz parte da análise.
- **Alvo de teste trancado (`G12EC`):**
  - Nunca inspecionado nem tocado para tuning, early stopping ou escolha de método de
    calibração.
  - Executado em **uma única passada** somente após congelamento e registro de hash
    de `PROTOCOL.md` e `configs/frozen_g12ec.yaml`.

### 2.2 Taxonomia de Classes e Padronização de Sinal

- **6 classes primárias:** `AF`, `SB`, `STach`, `1AVB`, `LBBB`, `RBBB`.
- **2 classes descritivas (fora do endpoint primário):** `NSR`, `AFL`.
- **Seleção de derivações:** sempre por `sig_name`, nunca por índice numérico, com
  asserção explícita de unidade física em `mV`.
  - Ordem canônica de 12 derivações:
    `["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]`.
  - 8 derivações independentes usadas por `ECG-JEPA` e `xresnet1d101`:
    `["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]`.
- **Taxa de amostragem padrão:** `250 Hz`.

### 2.3 Modelos (Clean-Room MIT / Apache-2.0)

Proibido copiar código GPL-3.0 (incluindo `helme/ecg_ptbxl_benchmarking`). Todas as
implementações permanecem clean-room sob licença MIT ou Apache-2.0:

1. **`xresnet1d101` (clean-room):** entrada de 8 derivações a `250 Hz`, treinado do
   zero no `PTB-XL` (folds 1 a 8).
2. **`ECG-JEPA`:** backbone SSL com entrada de 8 derivações a `250 Hz`, adaptado sob
   os mesmos protocolos de contabilidade de rótulos.

### 2.4 Escada de Adaptação (`L0` a `L5`)

Todos os degraus são avaliados com contabilidade estrita de rótulos: **todo rótulo
alvo lido em treino, validação, calibração ou ajuste de limiar conta dentro do
orçamento `N` reportado** (sem early stopping com rótulos extras).

- **`L0` (Source-only):** modelo treinado no `PTB-XL` avaliado diretamente no alvo.
- **`L1` (Sem rótulo alvo):**
  - Ajuste de prior via EM de Saerens (`Saerens et al.`) aplicado a ambos os modelos.
  - `AdaBN` (atualização de estatísticas de BatchNorm no alvo sem rótulo) para a CNN
    `xresnet1d101`.
- **`L2` (Calibração BCTS):** Bias-Corrected Temperature Scaling com $C + 1 = 7$
  parâmetros (1 temperatura compartilhada + 6 vieses por classe primária).
- **`L3` (Cabeça linear):** backbone congelado, re-treino apenas da cabeça linear com
  orçamento `N`.
- **`L4` (LoRA em dois braços):**
  - **Braço S (Source-initialized):** aplica LoRA sobre o modelo já ajustado na fonte
    (`PTB-XL`) e consolida pesos com `merge_and_unload()` em `fp32` antes da
    avaliação.
  - **Braço B (Backbone-direct):** aplica LoRA diretamente sobre o backbone SSL
    (`ECG-JEPA`) usando os rótulos do orçamento `N` no alvo.
- **`L5` (Full Fine-Tuning):** ajuste completo de todos os pesos, rodado **apenas**
  no orçamento de pool inteiro (`pool`).

### 2.5 Orçamentos de Rótulos e Replicações

- **Orçamentos absolutos:** `N` em `{256, 1024, pool}`.
- **Amostragem:** prevalência natural do site alvo (sem balanceamento artificial de
  classes), sem early stopping em conjunto de validação separado do alvo.
- **Sorteios pareados:** `K = 5` para `N = 256`, `K = 5` para `N = 1024`, e `K = 3`
  para `pool`. Os mesmos índices sorteados são compartilhados entre todos os métodos
  comparados.

### 2.6 Caracterização de Coorte, Endpoints e Diagnósticos

- **Table 1 por site:** 1 tabela descritiva por hospital/base gerada com `tableone`
  (`smd=True`, `pval=False`), tratando idades `>= 90` ou sentinelas `300` como
  categoria/teto `>=90`.
- **Endpoints primários:**
  - Macro-AUROC nas 6 classes primárias (`AF`, `SB`, `STach`, `1AVB`, `LBBB`, `RBBB`).
  - Calibration intercept e calibration slope de Van Calster.
- **Endpoints secundários:** ACE, ECE, Brier score e AUPRC.
- **Inferência estatística:** bootstrap pareado sobre os deltas entre degraus da
  escada com `B = 1000` reamostragens.
- **Diagnósticos de shift (sinal vs política de rotulagem):**
  - PSD de Welch por site (detecção de interferência de rede 50 Hz vs 60 Hz e
    características de filtragem).
  - Sonda de site (*site probe*) sobre os embeddings extraídos pelos modelos.
  - Auditoria de frequência cardíaca com `wfdb.processing.xqrs` contrastada contra os
    rótulos `SB` (bradicardia) e `STach` (taquicardia).

---

## 3. Recorte do `MIMIC-IV-ECG` (5.000 `subject_id` únicos, ODbL v1.0)

O `MIMIC-IV-ECG` (Open Access, licença ODbL v1.0) **nunca é usado para treinar pesos
publicados no Hugging Face**. Um recorte fixo de **5.000 `subject_id` únicos** é
utilizado estritamente para quatro tarefas de engenharia e diagnóstico:

1. **Entrega B (`wfdb` v7 FLAC `#1090`):** benchmark de roundtrip bit-exact, taxa de
   compressão e throughput junto aos 21.799 registros do `PTB-XL`.
2. **PSD de Welch:** referência espectral clínica dos EUA (rede de 60 Hz).
3. **Sonda de site nos embeddings:** projeção/classificação de domínio sem treino de
   pesos do modelo clínico no MIMIC.
4. **Validação objetiva do `wfdb.processing.xqrs`:** comparação da FC estimada pelo
   `xqrs` contra `rr_interval` do `MIMIC-IV-ECG`, sanitizando explicitamente valores
   sentinela (`29999`, `32767`, `65535`).

---

## 4. Entrega B: Benchmark `wfdb` v7 FLAC (`#1090`)

- Versão pinada: `wfdb @ git+https://github.com/MIT-LCP/wfdb-python.git@c22b3e0`.
- Validação de escrita e leitura no formato `516` com 12 derivações (split automático
  em `_0.dat` e `_1.dat`) e igualdade bit-exact em `d_signal`.
- Medição de razão de compressão e throughput de escrita/leitura nos 21.799 registros
  do `PTB-XL` + 5.000 registros do `MIMIC-IV-ECG`.
- Regra de armazenamento no Colab: nunca gravar dezenas de milhares de arquivos
  soltos no Google Drive FUSE; fazer staging em `/content/` (NVMe local) e persistir
  apenas shards empacotados e manifestos.

---

## 5. Pendências Obrigatórias da Fase 0

Nenhuma rodada de treino começa antes de fechar e documentar estas 5 verificações:

1. **`ECG-JEPA`:** confirmar licença exata dos pesos e do código, mapa de camadas
   para injeção de LoRA e normalização de entrada esperada (amplitude em `mV` vs
   z-score por derivação/registro).
2. **Ganho de ADC e unidades por site:** auditar `adc_gain`, `baseline` e `units`
   (confirmando `mV`) em `PTB-XL`, `Chapman-Ningbo`, `G12EC` e `MIMIC-IV-ECG`.
3. **Estado de filtragem do `Chapman-Ningbo`:** confirmar via metadados e PSD de
   Welch se os sinais estão brutos ou já filtrados (notch / passa-banda).
4. **Contagens por classe e subtipos de bloqueio:** tabular contagens das 6 classes
   primárias + `NSR`/`AFL` em cada split de `PTB-XL` e `Chapman-Ningbo` (além de
   contagem agregada de inventário do `G12EC` sem vazar escolhas) e medir a taxa de
   `IRBBB` e `ILBBB` para separar divergência de política de rotulagem em
   `RBBB`/`LBBB`.
5. **Ordem de derivações por `sig_name`:** verificar os nomes e a ordem das
   derivações em todos os sites, com atenção explícita a `aVL` e `aVF` no
   `MIMIC-IV-ECG`.

---

## 6. Cronograma de 3 Semanas, GPU Alvo e Gates Bloqueantes

| Fase | Janela | Ambiente / GPU | Entregáveis Principais |
| --- | --- | --- | --- |
| Fase 0 | Dias 1 a 2 | CPU (VPS / Colab CPU) | Scaffold, fechamento das 5 pendências, manifests de coortes, validação de `sig_name`/`mV`, Table 1 por site |
| Fase 1 | Dias 3 a 5 | CPU + Colab T4 | Entrega B (`wfdb` FLAC `#1090` em PTB-XL + 5.000 MIMIC), shards empacotados, PSD de Welch, auditoria `xqrs` (`rr_interval`, `SB`/`STach`) |
| Fase 2 | Dias 6 a 8 | Colab T4 | `xresnet1d101` clean-room, wrapper `ECG-JEPA`, treino fonte PTB-XL (folds 1-8/9/10), avaliação `L0` e sonda de site em `Chapman-Ningbo` |
| **Gate 1** | **Fim do Dia 8** | **Bloqueante antes da H100** | 5 pendências fechadas; treino/inferência validados na T4; testes de contabilidade de rótulos, `sig_name` e calibração verdes; shards no NVMe/Drive sem arquivos soltos |
| Fase 3 | Dias 9 a 12 | Colab H100 | Escada completa `L0` a `L5` em `Chapman-Ningbo` (`N` em `{256, 1024, pool}`, `K = 5/5/3`), Braço S (`merge_and_unload()` em `fp32`) vs Braço B, fechamento de hiperparâmetros |
| **Gate 2** | **Fim do Dia 12** | **Bloqueante antes do G12EC** | `PROTOCOL.md` e `configs/frozen_g12ec.yaml` congelados e commitados com hash SHA-256 registrado |
| Fase 4 | Dias 13 a 15 | Colab H100 | Passada única no teste trancado `G12EC` conforme protocolo congelado, sem re-tuning |
| Fase 5 | Dias 16 a 18 | CPU | Bootstrap pareado (`B = 1000`), métricas primárias/secundárias, Table 1 final e figuras |
| Fase 6 | Dias 19 a 21 | CPU | Relatório final, auditoria de licenças (pesos publicados 100% CC BY 4.0) e empacotamento reprodutível |

---

## 7. Fora do Núcleo (Fase 2 Opcional)

Itens explicitamente separados do núcleo de 3 semanas para evitar dispersão:

- **`ECG-FM`:** avaliação futura em ambiente Python 3.10 isolado.
- **`nstdb`:** injeção sintética de ruído respeitando a consistência física da lei de
  Einthoven entre derivações.
- **`PTB-XL+`:** incorporação de features derivadas complementares.
- **Concordância de máquina no `MIMIC-IV-ECG`:** avaliação secundária frente a laudos
  de máquina (somente avaliação, sem treino de modelos).
