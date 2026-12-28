- [ ] **Sem scraping:** zero código ou dado puxado do site/app real do PetFinder.my.
- [ ] **100% digital:** nenhuma venda de produto físico, estoque ou logística de entrega (voucher digital de serviço vet + simulação explícita).
- [ ] **Licença limpa:** código próprio em licença MIT/Apache 2.0 (sem copiar código GPL).
- [ ] **Demo online funcional:** link aberto (ou restrito aos juízes se precisar) aceitando **inputs novos** e sem quebrar em *edge cases*.
- [ ] **Manter no ar:** deixar app e links ativos até o fim do julgamento (anúncio previsto em 30/04/2027).
- [ ] **Kaggle Notebook público:** rodando ponta a ponta, com `GroupKFold`, TF-IDF *dentro* do fold, baseline comparado, calibração e análise de erro honesta.
- [ ] **Writeup ≤ 1.500 palavras:** explica quem paga, como o dinheiro chega aos abrigos/resgatistas, o que é simulado, validação do modelo, salvaguardas contra bots/abuso e **custo mensal de hospedagem + inferência por 1.000 usuários ativos vs. arrecadação esperada**.
- [ ] **Vídeo demo ≤ 3 minutos:** em inglês, claro, mostrando o sistema funcionando de verdade com input novo (essa é a peneira do Top 100).
- [ ] **Submissão final enviada (não rascunho):** enviada antes de **28/02/2027 às 23:59 UTC** (18:59 EST em Toronto).

---

## Status no repositório (checagem local — não substitui os itens acima)

| Item | Evidência neste repo | Situação |
|---|---|---|
| Sem scraping | `core/`, `app.py` e `notebooks/train_model.py` só leem `data/train.csv` local; nenhuma chamada HTTP nem ao site/app real | atendido no código |
| 100% digital | o voucher é serviço veterinário digital; `core/batch_sim.py` só simula pagamento/escrow, sem estoque nem entrega | atendido no código |
| Preços calibrados em fontes publicadas | `SimulationAssumptions`: lista clínica RM 350 (faixa publicada Selangor/KL: gata RM 250-600, cão RM 180-800), tutor RM 230 (economia RM 120 / 34%), desconto ocioso 0.4857 → custo clínica ~RM 180 (SPCA Selangor, `spca.org.my`), vacina RM 50, abrigo RM 250/mês (gata) e RM 415/mês (cão) só como custo evitado (NÃO receita); taxas publicadas FPX Billplz Basic RM 1.25 fixo (default) vs DuitNow QR HitPay 1.2% vs TNG eWallet MDR 0.5% a partir de 01/01/2027 (isento até RM 4.000/mês). Tooltips (`help=`) em todos os controles da Aba 1 e nos principais da Aba 2 dizem se é VERIFIED (publicado) ou ASSUMED | atendido no código |
| Licença limpa | `LICENSE` (MIT), código próprio, nenhuma dependência GPL | atendido |
| Demo online funcional | `app.py` (2 abas: batch simulado + scorer) e `tests/test_app.py` (19 testes `AppTest`: JSON inválido, JSON não-dict, CSV ilegível, `Age`>255, `Fee`>1000, frame vazio, artefato ausente) | falta publicar o link público |
| Manter no ar | — | não iniciado (depende do deploy) |
| Kaggle Notebook público | `notebooks/kaggle_submission.ipynb` (autocontido, 16 células de código; `tests/test_kaggle_notebook.py` garante paridade numérica com `core/`): `GroupKFold` por `RescuerID`, TF-IDF dentro do fold, 5 variantes comparadas (baselines `logreg_numeric` + `text_only`, `B_listing_features`, `C_blend_90` e `D_rescuer_history`, esta última só no protocolo quente), calibração de Platt (logística, cross-fitted) + Brier, 4 figuras do writeup (a 4ª com painel de `PhotoAmt`), leitura de slices incluindo o `PhotoAmt == 0`, assinatura dos folds `402a7409d04d` impressa e tabela de ablação rotulada A/B/C_blend_90/D, 3 exemplos de `pred_contrib`, unit economics; dois protocolos rotulados (`cold_start` PRIMÁRIO / `warm_history` OTIMISTA); a regra de exportação (`EXPORTABLE_VARIANTS`, maximiza AUC OOF no protocolo primário) escolhe `C_blend_90`. `notebooks/train_model.py` continua sendo o espelho CLI que gera o artefato | falta publicar no Kaggle |
| Writeup ≤ 1.500 palavras | fatos verificados, EDA e baselines em `PROJECT_BRIEF.md`; separação verificado/assumido/simulado em `README.md` | texto do Writeup não escrito |
| Modelo treinado (artefato real) | `artifacts/model.joblib` + `artifacts/metrics.json` + `artifacts/train_log.txt`: variante `C_blend_90` (0.90 x LightGBM regularizado na matriz de 49 colunas + 0.10 x TF-IDF `LogisticRegression` sobre `Description`, ambos ajustados dentro do fold), protocolo PRIMÁRIO `cold_start` (GroupKFold por `RescuerID`) — AUC 0.7542, PR-AUC 0.5470, Brier 0.1676, Top10% 65.9% (2.35x sobre 28.0%), calibração de Platt (a=1.1543, b=0.0967) Brier 0.1673 / AUC 0.7541 / Top10% 65.7%; em `warm_history` (OTIMISTA) 0.7849 / 71.0%; números completos em `TRAIN_REPORT.md`. `VERIFIED_TOP10_PRECISION = 0.659` no app/simulação (o 0.676/2.41x antigo era referência otimista `warm_history`) | atendido |
| Vídeo demo ≤ 3 minutos | — | pendente |
| Submissão final antes de 28/02/2027 | — | pendente |

Verificação local: `pytest -q` (171 testes, ~57 s) e `python -m compileall app.py core notebooks tests`.
