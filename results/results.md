# results.md: wyniki końcowe

Wpisujemy tylko liczby z plików w `results/`. Brak wyniku to `TODO`. Uzupełnia Jakub, sprawdza Kacper.
Liczby w formacie średnia ± odchylenie. Plan i definicje: `PLAN.md`.

## Status

| Przebieg | Data | Commit | Plik CSV | Status |
|---|---|---|---|---|
| CV (5x2) | TODO | TODO | TODO | nie uruchomiony |
| Finalny test (5 seedów) | TODO | TODO | TODO | nie uruchomiony |

Sprzęt: TODO (dokładny model CPU, RAM, system, `n_jobs`)

## 1. Najważniejszy wynik

TODO: jedno zdanie, np. ile cech wystarcza, ile tracimy na F1 i ile zyskujemy na czasie.

## 2. Dane

| | Wiersze | Udział ataków |
|---|---|---|
| Trening, oryginalny | TODO | TODO |
| Trening, bez duplikatów | TODO | TODO |
| Test | TODO | TODO |

## 3. Najmniejsze wystarczające k (z CV)

Najmniejsze k, przy którym średni F1 spada najwyżej o 0,01 względem wszystkich cech.

| Metoda | DT | RF | HistGB | LR |
|---|---|---|---|---|
| random | TODO | TODO | TODO | TODO |
| f_test | TODO | TODO | TODO | TODO |
| mutual_info | TODO | TODO | TODO | TODO |
| fcq | TODO | TODO | TODO | TODO |
| rf_importance | TODO | TODO | TODO | TODO |
| mrmr | TODO | TODO | TODO | TODO |
| mrmr_quotient | TODO | TODO | TODO | TODO |
| mifs | TODO | TODO | TODO | TODO |
| fmifs | TODO | TODO | TODO | TODO |
| **dcor_fcq** | TODO | TODO | TODO | TODO |

## 4. Finalny test

Jedna tabela na klasyfikator, k z sekcji 3. Czas predykcji na jedną próbkę: `predict_time` z CSV dotyczy całego zbioru, więc podziel go przez `test_size`.

### RandomForest

| Metoda | k | F1 | Precision | Recall | FPR | MCC | ROC-AUC | PR-AUC | Trening [s] | Predykcja [µs] |
|---|---|---|---|---|---|---|---|---|---|---|
| all_features | 42 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| random | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| f_test | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| mutual_info | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| fcq | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| rf_importance | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| mrmr | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| mrmr_quotient | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| mifs | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| fmifs | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| **dcor_fcq** | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### DecisionTree

TODO: ta sama tabela

### HistGradientBoosting

TODO: ta sama tabela

### LogisticRegression

TODO: ta sama tabela

## 5. Czas selekcji

| Metoda | Czas na jednym foldzie [s] |
|---|---|
| f_test | TODO |
| mutual_info | TODO |
| fcq | TODO |
| rf_importance | TODO |
| mrmr | TODO |
| mrmr_quotient | TODO |
| mifs | TODO |
| fmifs | TODO |
| dcor_fcq | TODO |

## 6. Czy różnice są istotne?

Test F dla 5x2 CV z poprawką Holma, metryka F1. Wpisz różnicę F1 (dcor_fcq minus druga metoda) i p po poprawce. Osobna tabela dla każdego klasyfikatora.

| dcor_fcq kontra | k = 5 | k = 10 | k = 19 |
|---|---|---|---|
| random | TODO | TODO | TODO |
| f_test | TODO | TODO | TODO |
| mutual_info | TODO | TODO | TODO |
| fcq | TODO | TODO | TODO |
| rf_importance | TODO | TODO | TODO |
| mrmr | TODO | TODO | TODO |
| mrmr_quotient | TODO | TODO | TODO |
| mifs | TODO | TODO | TODO |
| fmifs | TODO | TODO | TODO |

## 7. Wybrane cechy

Pierwsze 10 cech według dcor_fcq na całym treningu bez duplikatów: TODO

## 8. Wnioski

- Co potwierdziły wyniki: TODO
- Co nie wyszło albo zaskoczyło: TODO
- Ograniczenia: TODO

## Historia zmian

| Data | Kto | Co zmieniono i dlaczego |
|---|---|---|
| 2026-12-23 | | Utworzono pusty szablon |
