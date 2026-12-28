# PROJECT_BRIEF — petfinder-ai-fur-good

MIT-licensed open source starter for the Kaggle competition **PetFinder.my - AI Fur Good**.

## Fatos verificados (regras da competição)

- Competição: PetFinder.my - AI Fur Good (https://www.kaggle.com/competitions/petfinder-ai-fur-good).
- Início: 15/12/2026 | Prazo final: 28/02/2027 (23:59 UTC) | Anúncio previsto: 30/04/2027.
- Prêmios: USD 50.000 (Main Track: 20k / 10k / 5k + 3 Category Awards de 5k: Budget Deployment, Community Engagement, Premium Feature).
- Times: 1 a 5 pessoas (1 submissão/Writeup por time). Licença dos vencedores: open source (MIT/Apache 2.0 código + CC BY 4.0 texto).
- 4 entregáveis obrigatórios:
  1. Sistema digital funcional no ar aceitando inputs novos (100% digital, pagamentos simulados/sandbox permitidos).
  2. Kaggle Notebook público rodando ponta a ponta com ML/DS real (não "bolted-on analytics").
  3. Writeup <= 1.500 palavras explicando quem paga, como o dinheiro chega aos abrigos/resgatistas, o que é simulado, validação do modelo e custo mensal estimado de hospedagem + inferência por 1.000 usuários ativos vs. arrecadação esperada.
  4. Vídeo demo <= 3 min (peneira inicial para o Top 100).
- Rubrica visível (90%): Data Science & Modeling (30%), Impact & Viability (30%, inclui motivo realista para usuários/donos/patrocinadores pagarem + salvaguardas contra bots/abuso), Functionality & User Experience (20%, lida com inputs novos e edge cases sem quebrar), Operating Cost & Margin (10%).
- Juízes: Andy Koh (PetFinder.my / KindMeal.my, métrica "lives changed per ringgit"), Kelvin Cheah (SPCA Selangor), TP Lim (Roots & Shoots Malaysia), Martyna Plomecka (Google DeepMind), Benjamin Minixhofer (PhD Cambridge, prefere modelos pequenos, eficientes e especializados).
- Dados externos/sintéticos: permitidos datasets públicos gratuitos (ex.: bot-traffic, veterinary, donor benchmarks) e logs sintéticos documentados para checkout/patrocínio.

## Fatos verificados (contexto Malásia)

- Sistema instantâneo de QR code local: DuitNow QR (análogo ao PIX/UPI); estrangeiros/turistas sem conta local não abrem DuitNow facilmente.
- Janeiro de 2024: golpistas usaram mensagens de chat e QR codes falsos se passando por ONGs reais na Malásia (PAWS, Second Chance Animal Society, HOPE Johor); contas foram congeladas e a confiança pública em doações caiu.

## Fatos verificados (EDA real do dataset starter)

- Adoption Prediction train.csv: 14.993 linhas, 24 colunas. Nulos: Name (1.265), Description (13).
- AdoptionSpeed (%): 0=2.7%, 1=20.6%, 2=26.9%, 3=21.7%, 4=28.0% (>100 dias, "encalhado").
- Concentração geográfica: 41326 (Selangor) = 8.714 (58.1%) + 41401 (Kuala Lumpur) = 3.845 (25.6%) -> 83.7% no Klang Valley.
- RescuerID: 5.595 únicos. 50.8% dos animais vêm de micro-resgatistas com 1–5 animais (3.783 contas com 1 animal + 1.415 com 2–5). Só 7 contas têm 100+ animais (10.9%).
- Fee: 12.663 (84.5%) são RM 0; 1.470 entre RM 1–100; 816 entre RM 101–500; 44 > RM 500 (max 3.000).
- Status médico: Vaccinated (1=5.898, 2=7.227, 3=1.868); Dewormed (1=8.397, 2=4.815, 3=1.781); Sterilized (1=3.101, 2=10.077, 3=1.815). Health=3 (grave) são apenas 34 casos (0.2%).
- Confounder crítico (Age x Sterilized): cães não castrados têm mediana 2 meses (22.4% encalhados) vs. castrados 15 meses (41.7% encalhados) e desconhecido 9 meses (43.4%). Gatos: não castrados 3 meses (20.3%) vs. castrados 12 meses (41.5%) e desconhecido 4 meses (38.0%). Castrar NÃO acelera adoção nos dados; incerteza médica e idade é que pesam.
- Pawpularity (9.912 registros): as 12 flags binárias têm correlação quase zero com Pawpularity (maior: Blur=-0.024, Group=+0.016). Não usar como modelo principal de foto.

## Baselines reais já medidos (referência histórica; target: AdoptionSpeed == 4)

- 1. Baseline LogReg (numérica simples): AUC=0.6237 | PR-AUC=0.3744 | Brier=0.1947 | Top10%=42.4% (1.51x) | Top20%=40.6% (1.45x)
- 2. Só Texto (TF-IDF OOF): AUC=0.6284 | PR-AUC=0.3715 | Brier=0.1948 | Top10%=41.6% (1.49x) | Top20%=40.1% (1.43x)
- 3. LGBM (tabular+kw): AUC=0.7525 | PR-AUC=0.5370 | Brier=0.1683 | Top10%=65.0% (2.32x) | Top20%=57.9% (2.07x)
- 4. LGBM (+TF-IDF OOF): AUC=0.7562 | PR-AUC=0.5431 | Brier=0.1674 | Top10%=65.9% (2.35x) | Top20%=58.0% (2.07x)
- 5. LGBM (+rescuer_total_posts): AUC=0.7758 | PR-AUC=0.5637 | Brier=0.1625 | Top10%=67.6% (2.42x) | Top20%=59.4% (2.12x)
  * Nota anti-leakage: no código final de treino, o TfidfVectorizer + modelo de texto DEVE ser ajustado DENTRO de cada fold do GroupKFold, e o modelo deve ser reportado COM e SEM rescuer_total_posts (cold start de resgatista novo = 1).
  * Nota de protocolo (correção registrada ao implementar `notebooks/train_model.py`): as variantes 3–5 acima incluem `rescuer_total_posts`; o ganho da variante 5 sobre a 4 (0.7758 vs. 0.7562) só existe quando o histórico do resgatista é informativo na validação, logo esses números NÃO são reproduzíveis no protocolo `cold_start` (GroupKFold por RescuerID, em que `rescuer_total_posts` fica constante = 1 em toda a validação). Eles correspondem ao protocolo `warm_history` (StratifiedKFold por linha, OTIMISTA: o mesmo RescuerID pode aparecer em treino e validação). O script de treino passou a reportar os dois protocolos rotulados e nunca misturados — `cold_start` é o PRIMÁRIO (resgatista novo em produção; 50.8% dos animais vêm de contas com 1–5 animais) e `warm_history` é o SECUNDÁRIO/OTIMISTA. Todo número de headline (Top10%, lift) deve citar o protocolo.
  * **Ablation de features/texto/calibração** (`scripts/ablation_upgrade.py` → `reports/ablation_upgrade.md`, mesmos folds do protocolo PRIMÁRIO `cold_start`, TF-IDF ajustado DENTRO do fold, calibração de Platt cross-fitted): `logreg_numeric` AUC=0.7373 | Top10%=62.1%; `text_only` 0.6277 | 41.9%; `B_listing_features` (matriz de 49 colunas: 46 features numéricas + 3 categóricas nativas do LightGBM) 0.7510 | 65.5%; `C_blend_90` (0.90 x LightGBM regularizado + 0.10 x TF-IDF LogReg) **0.7542 | 65.9% (2.35x)** — vencedor e receita embarcada; `D_rescuer_history` só é treinável no protocolo `warm_history` (0.7849 | 71.0%).
  * **Resultado do modelo EMBARCADO** (medido por `notebooks/train_model.py` → `artifacts/model.joblib` + `artifacts/metrics.json`, detalhado em `TRAIN_REPORT.md`, retreino de 2026-12-28): variante `C_blend_90` sob o protocolo PRIMÁRIO `cold_start` — AUC=0.7542 | PR-AUC=0.5470 | Brier=0.1676 | Top10%=**65.9%** (2.35x sobre 28.0%) | Top20%=59.1% (2.11x); depois da calibração de Platt (a=1.1543, b=0.0967): Brier 0.1673, AUC 0.7541, Top10%=65.7%. No protocolo `cold_start` a coluna `rescuer_total_posts` é a constante de cold start (valor 1) em treino e validação, porque o GroupKFold por `RescuerID` nunca deixa o histórico do resgatista ser informativo fora do fold. **Os números 0.676 / 67.6% / 2.42x e AUC 0.7758 das linhas 3–5 acima são referência histórica OTIMISTA (`warm_history`) e NÃO são o resultado do modelo embarcado** — não devem ser citados como desempenho do modelo em produção. `core/batch_sim.py::VERIFIED_TOP10_PRECISION = 0.659` (lift 2.35x) carrega exatamente o número do modelo embarcado.

## Tese do produto e separação de Hipóteses / Simulações

- Motor de caixa (SIMULADO — não existe no dataset starter): compra coletiva de vouchers digitais de castração/vacina em horário ocioso de clínicas parceiras no Klang Valley (Selangor + KL), inspirada no team-purchase (Pinduoduo) + mutirões de alto volume (Potong Royong / Humane Alliance). Tutores comuns pagam menos pelo serviço no próprio pet; uma fração subsidia vouchers para micro-resgatistas. Pagamento (FPX por tarifa fixa publicada da Billplz Basic, RM 1.25; DuitNow QR HitPay 1,2% e TNG eWallet MDR 0,5% só como comparação) e escrow até confirmação da clínica são simulados. Os preços-base vêm de referências publicadas na Malásia (clínica particular Selangor/KL: gata RM 250–600, cão RM 180–800; SPCA Selangor: vacina RM 50, vacina+castração RM 180; abrigo ~RM 250/mês gata e ~RM 415/mês cão, como custo evitado, não receita); o app nunca pagou esses valores.
- Motor de ML (REAL — treinado nos 14.993 registros): LightGBM prevê probabilidade de encalhe >100 dias (AdoptionSpeed == 4) para alocar os vouchers subsidiados nos animais com maior risco real e fechar incerteza médica (status=3), maximizando "lives changed per ringgit".
- Hipóteses em aberto (marcar explicitamente como assumidas no Writeup e na UI): taxa de conversão de tutores, desconto real de clínicas parceiras, taxa de fechamento do lote em 24h–72h, % de no-show e % de subsídio cruzado por vaga.

## Métricas de sucesso

- ML (Notebook): superar baseline LogReg (0.6237) com validação estrita GroupKFold por RescuerID, TF-IDF nested dentro do fold, calibração de probabilidade (Brier/curva), Lift@Top10% e Lift@Top20% (métrica real de alocação de orçamento limitado), e análise de erro por espécie, Klang Valley vs. outros estados, e cold start de resgatista.
- Negócio (Writeup/App): arrecadação simulada por 1.000 usuários ativos/mês, custo mensal de hospedagem + inferência por 1.000 usuários ativos (~USD 0 em CPU/tier grátis), e eficiência líquida de alocação (Top10% = 65.9% vs. 28.0% aleatório, lift 2.35x, protocolo `cold_start` — modelo embarcado `C_blend_90`; o ~67.6% de versões anteriores era referência otimista `warm_history`).

## Regras de engenharia deste repositório

- Sem API de LLM em runtime: inferência 100% local (CPU), custo marginal próximo de zero.
- Núcleo Python puro em `core/`, sem camadas de agente/API headless; a UI fina é `app.py`.
- Nenhum scraping/consulta ao site real PetFinder.my; nenhuma mercadoria física/logística; nenhum código GPL copiado (ex.: sheltermanager/asm3).
- Fatos verificados, hipóteses e simulações nunca aparecem misturados: `core/batch_sim.py` é marcado como SIMULAÇÃO e todos os parâmetros não observados vivem em `SimulationAssumptions` com o prefixo de documentação "ASSUMED" e `is_assumed=True`.
