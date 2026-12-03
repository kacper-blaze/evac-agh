# Ewakuacja Miasteczka Studenckiego AGH – Social Force Model

Symulacja ewakuacji tłumu (Helbing, Farkas, Vicsek 2000). Wynik: wideo MP4, tabele CSV, wykresy.
Stan po etapie 2 – szczegóły zmian, założenia i wyniki kontrolne: **`ETAP2_WDROZENIE.md`**.
Pełna lista argumentów uruchomieniowych oraz parametrów konfiguracji: **`USTAWIENIA_I_PARAMETRY.md`**.

## Szybki start
```
pip install -r requirements.txt

# etap 2: nowa mapa (8 bram, płot L1), wszystkie nowe moduły
python run.py scenarios/etap2.yaml                              # pożar od grilla, wariant normalny
python run.py scenarios/etap2.yaml --variant remont_czwartek    # zamknięte W2, W4, Z1, Z2
python run.py scenarios/etap2.yaml --event huk --seed 7         # inne zdarzenie i miejsce (pozar | huk | pakunek | burza)
python run.py scenarios/etap2.yaml --event pozar --weather deszcz
python run.py scenarios/etap2.yaml --map bez_plotow --event gaz --weather zmiana_wiatru
python run.py scenarios/etap2.yaml --set stewards.enabled=true  # służby porządkowe przy bramach
python run.py scenarios/etap2.yaml --set behaviour.group_return.share=0.15   # wracanie po znajomych
python run.py scenarios/etap2.yaml --n 6000 --no-video          # sama statystyka

# seria: 4 warianty x liczebności x ziarna -> results/matrix.csv + matrix_summary.csv/.md (średnia ± 95% CI)
python run_matrix.py scenarios/etap2.yaml --n 3000 6000 10000 --workers 4 --video-first

# plan czynnikowy: 4 konfiguracje bram × zdarzenie × pogoda × ziarno
python run_matrix.py scenarios/etap2.yaml --n 3000 --events pozar huk gaz --weathers bez_wiatru deszcz ciemnosc zmiana_wiatru --seeds 1 2 3

# zamiast zmiany konfiguracji bram: 4 geometrie płotów, przy normalnym otwarciu bram
python run_matrix.py scenarios/etap2.yaml --maps plot_gora plot_dol oba_ploty bez_plotow --variants normalny --events pozar huk --weathers bez_wiatru deszcz --n 3000 --seeds 1 2 3

# etap 1 (stara mapa, stare zachowanie) - działa bez zmian
python run.py scenarios/juwenalia.yaml
```
Wyniki: film `results/<nazwa>.mp4`, a tabele i wykresy w osobnym folderze przebiegu `results/<nazwa>/`:
`*_summary.csv`, `*_gates.csv`, `*_timeseries.csv`, `*_agents.csv`, `*_events.csv`,
`*_ruszenie_vs_odleglosc.csv`, `*_krzywa_ewakuacji.png`, `*_mapa_zatorow.png` (w seriach także `*_config.yaml`).
`<nazwa>` = liczba osób, wariant bram, zdarzenie, mapa, pogoda, ziarno, np. `N3000_normalny_spirytus_wiatr_zmienny_s42`.
Zbiorcze pliki serii (`matrix.csv`, `matrix_summary.csv/.md`) zostają bezpośrednio w `results/`.

## Co jest czym
| plik | rola |
|---|---|
| `evac/config.py` | wszystkie parametry i wartości domyślne; warianty (`variants:`), zestawy zdarzeń (`event_presets:`) |
| `evac/geometry.py` | mapa → siatka: ściany, płoty (linie), tunele i futryny bram, osiągalność, przejście w płocie |
| `evac/fields.py` | nawigacja (Dijkstra, z kosztem dymu/stref), dym: dyfuzja (stary) i adwekcja z wiatrem (nowy) |
| `evac/agents.py` | tworzenie agentów: grupy, typy (zwykli / ignorujący / panikujący / gapie), skupiska, znajomość bram |
| `evac/engine.py` | fizyka SFM: jądro pętlowe (Numba) i wariant NumPy |
| `evac/sim.py` | pętla główna |
| `evac/events.py` | zdarzenia: pożar, huk, pakunek, burza, blokada bramy, awaria nagłośnienia, płonący alkohol, petardy, pojazd (koparka) |
| `evac/weather.py` | niezależna pogoda: harmonogram / błądzenie wiatru, deszcz, ciemność, śliskość, strefa pożaru |
| `evac/alarm.py` | alarm etapowy (nieświadomy → zauważył → zdecydował → ucieka) i gapie |
| `evac/choice.py` | wybór wyjścia: softmax, znajomość bram, naśladowanie, lokalny zator |
| `evac/injury.py` | obrażenia stopniowane (dawka urazu) |
| `evac/stats.py`, `evac/render.py` | tabele, wykresy, mapa zatorów, wideo |
| `scripts/bottleneck.py` | test wąskiego gardła vs literatura |
| `scripts/sensitivity.py` | analiza wrażliwości (jeden parametr naraz) |
| `scripts/make_extras.py` | generuje `scenarios/mapa_dodatki.json` (tunele, ławki, grille przy ścieżkach i wokół placu asfaltowego, przykładowe drzewa) |

## Mapa
* `scenarios/mapa_ms.json` – mapa zespołu, **bez żadnych ręcznych zmian**; po aktualizacji wystarczy ją podmienić.
* `scenarios/mapa_dodatki.json` – to, czego w mapie zespołu nie ma: tunele W1–W3 (jako wektor wyciągnięcia bramy),
  ławki z OSM, **przykładowe** grille i drzewa (`"przykladowe": true`). Jeśli mapa zespołu sama zawiera daną sekcję
  (`tunele`, `lawki`, `grille`, `drzewa`), wygrywa mapa.
* Loader jest tolerancyjny: brak sekcji = pusta; przeszkoda to `obrys`, `linia` (+`grubosc_m`) albo `xy` (+`promien_m`);
  nieznana forma = ostrzeżenie, nie błąd.
* Liczba osób (`agents.count`) dotyczy części **aktywnej** – tam, skąd da się dojść do otwartej bramy.

## Zasada przełączników
Każdy nowy moduł ma przełącznik w YAML-u, a wartości domyślne w `evac/config.py` odtwarzają zachowanie sprzed etapu 2
(`alarm.mode: legacy`, `exits.choice.mode: legacy`, `injury.mode: legacy`, `hazard.model: legacy`, `events: []`, ...).
`scenarios/etap2.yaml` włącza wszystko naraz; pojedyncze moduły można wyłączać przez `--set`, np.
`--set alarm.mode=legacy --set behaviour.density_speed.enabled=false`.

## Pogoda i zdarzenia

`--weather` wybiera `weather_presets`, niezależnie od `--event`. Wbudowane pogody:
`bez_wiatru`, `wiatr`, `zmiana_wiatru` (zwrot z kierunku wschodniego na północny w 120 s),
`wiatr_zmienny` (powolne błądzenie wokół średniej), `deszcz`, `ciemnosc`, `deszcz_i_wiatr`.
Wartości domyślne bez YAML-a mają `weather.enabled: false` i korzystają ze starego `hazard.wind`.
Scenariusz etapu 2 domyślnie wybiera `wiatr_zmienny`.

Wiatr przenosi dym i wydłuża strefę pożaru po **zawietrznej**, czyli tam, dokąd niesie dym.
Zmiana zagrożenia może zmienić wybór bramy także przed wykryciem zatoru.
Deszcz zmniejsza wzrost pożaru i emisję dymu, spowalnia ludzi, zwiększa ich efektywny promień
oraz opóźnia reakcję (silniej pod dachem). Początkowe skupiska przesuwają się od grilli w pobliże
zadaszonych przejść. Ciemność zmniejsza prędkość, widoczność i początkową znajomość bram.

Zestawy zdarzeń w `scenarios/etap2.yaml`: `pozar`, `huk`, `pakunek`, `wybuch`, `gaz`,
`konstrukcja`, `tlum`, `burza`, `awaria_naglosnienia`, `zlozone` oraz dotychczasowe
`pozar_bez_naglosnienia` i `pozar_blokada_W1`.
Wybuch oznacza abstrakcyjną strefę wykluczenia, impuls paniki i zadaną liczbę poszkodowanych.
Chmura substancji ma osobne pole transportu z wolniejszym zanikiem i słabszym unoszeniem przez wiatr.
Przewrócona konstrukcja fizycznie blokuje fragment siatki. `tlum` zmienia rozmieszczenie początkowe
bez zewnętrznego zagrożenia; miejsce sceny można wskazać przez `xy`.

Burza kieruje ludzi pod zadaszone przejścia, gdzie otrzymują stan `SHELTERED` i przestają się poruszać.
Wyniki rozdzielają `w_schronieniu` od `ewakuowani`, a CSV agentów zapisuje `t_schronienia_s`.
Przejścia są uproszczonymi schronieniami bez limitu pojemności. Burza wymaga co najmniej jednego
otwartego zadaszonego przejścia. Wszystkie nowe współczynniki są ilustracyjne i wymagają kalibracji.

Serie mają osobne kolumny mapy i pogody; agregacja i nazwy plików rozdzielają kombinacje czynników.
Szczegóły konfiguracji: `USTAWIENIA_I_PARAMETRY.md`.

## Scenariusze z zajęć

| zestaw / pogoda | co się dzieje |
|---|---|
| `--event spirytus` | rozlany i podpalony spirytus: płonąca kałuża (do 3 m), gaśnie po 90 s; **reakcja lokalna** |
| `--event maly_pozar` | mały pożar grilla, ugaszony po 2 min; **reakcja lokalna** |
| `--event maly_pozar_eskalacja` | mały pożar, którego nikt nie gasi; po 90 s ogłoszona ewakuacja całego terenu |
| `--event wybuch_gazu` | wybuch butli przy grillu (strefa, poszkodowani, panika), po 2 s pożar w tym samym miejscu |
| `--event petardy` | 15 petard w ciągu 2 min w promieniu 40 m; co 10. rani kogoś obok; **reakcja lokalna** |
| `--event wiele_ognisk` | 3 grille zapalają się w ciągu 60 s |
| `--event grill_fajerwerki` | pali się grill, 15 s później ktoś puszcza fajerwerki obok (20 wystrzałów) |
| `--event koparka` | student UEK jedzie koparką od północy, na południu palą się 2 śmietniki, po 30 s pół litra z Kapitolu się pali |
| `--event sama_koparka` | sama koparka, do porównania |
| `--weather slisko` | śliskie miasteczko: wolniej, słabsze przyspieszanie, łatwiej upaść w ścisku, poślizgnięcia przy biegu |

```
python run.py scenarios/etap2.yaml --event koparka
python run.py scenarios/etap2.yaml --event grill_fajerwerki --weather slisko
python run_matrix.py scenarios/etap2.yaml --variants normalny --n 3000 --events spirytus wybuch_gazu petardy wiele_ognisk grill_fajerwerki koparka --weathers bez_wiatru slisko --seeds 1 2 3 --workers 4
```
Nowe typy zdarzeń (`spill`, `firecrackers`, `vehicle`) oraz `count`, `t_spread_s`, `at: prev` są opisane
w `USTAWIENIA_I_PARAMETRY.md` (rozdz. 5). Miejsca Kapitolu, śmietników i trasa koparki są **umowne**
(regiony w `scenarios/etap2.yaml`); można je podać dokładnie przez `xy`. W wynikach: `potraceni_przez_pojazd`,
`poslizgniecia`, `slisko_poziom`.

### Reakcja lokalna (małe zdarzenia)

Przy małym zdarzeniu (`response: local` w zdarzeniu) nie ma ewakuacji całego terenu: brak komunikatu
globalnego, zdarzenie zauważają tylko osoby w promieniu `notice_radius_m`. Kto stoi bliżej niż `safe_radius_m`,
odsuwa się na bezpieczną odległość i zostaje; do domu idzie tylko część `leave_share`, panikujący i ci,
których panika przekroczy `alarm.local.leave_panic`. Zarażanie paniką jest słabsze (`alarm.local.contagion_factor`),
a ludzie się uspokajają (`calm_per_s`), więc mały incydent nie wywołuje lawiny ucieczki. Po wygaśnięciu
zdarzenia impreza trwa dalej, a symulacja kończy się, gdy nikt już nie wychodzi. `escalate_after_s`: jeśli
zdarzenie nadal trwa po tym czasie, ogłaszana jest ewakuacja całego terenu. Jedno zdarzenie bez
`response: local` (np. wybuch, koparka) oznacza zwykłą ewakuację. Wyniki: `reakcja`, `odsuneli_sie`, `eskalacja_s`.
Przykład (N = 1000, ziarno 42): spirytus - do domu poszło ok. 2%, mały pożar ok. 17%, petardy ok. 24%,
mały pożar bez gaszenia - eskalacja po 90 s i ewakuacja 100%. Liczby ilustracyjne, bez kalibracji.

## Ponowny wybór wyjścia przy zatorach

Etap 2 włącza `exits.choice.adaptive.enabled: true`. Agenci porównują przewidywany czas
dojścia i obsługi kolejki, uwzględniając osoby już idące do danej bramy oraz jej przepustowość.
Wracają do tej oceny także wtedy, gdy sami jeszcze nie utknęli. Osoba blisko początku kolejki
nie dostaje kary za tłum stojący za nią. Decyzje są rozłożone w czasie, a po każdej zmianie
prognoza obciążenia jest aktualizowana przed decyzją następnej osoby.

Domyślnie potrzeba co najmniej 8 s i 15% przewidywanej oszczędności, a między zmianami
mija przynajmniej 15 s. Zamknięcie bramy lub bezpośrednie zagrożenie pozwala zareagować wcześniej.
Sprawdzana jest znajomość bramy i jej rzeczywista osiągalność, także na mapach podzielonych płotami.
Wykrywanie utknięcia ocenia postęp w kierunku wyjścia, więc ruch w miejscu nie zeruje czekania.

W tym wariancie zakładamy wymianę informacji o kolejkach (`information: shared`). Wariant
`visible` ogranicza tę informację do widocznych bram. Ustawienie
`--set exits.choice.adaptive.enabled=false` przywraca poprzednią regułę wyboru.
Parametry prognozy i decyzji są ilustracyjne, wymagają kalibracji.

## Testy
```
python tests/test_regression.py     # stare ustawienia + to samo ziarno = wyniki identyczne z kodem sprzed zmian
python tests/test_new_map.py        # płot szczelny, 4 warianty, nikt w odciętej części, zdarzenia, alarm etapowy
python tests/test_backends.py       # zgodność jądra pętlowego i NumPy
python tests/test_map_geometry.py   # stara mapa
python -m pytest -q tests/test_weather_events.py   # pogoda, nowe zdarzenia, niezależność czynników
python -m pytest -q tests/test_new_scenarios.py    # spirytus, petardy, wiele ognisk, koparka, ślisko
```

## Backend fizyki
`engine.backend: auto` używa Numby, jeśli jest zainstalowana (kompilacja sprawdzona, Numba 0.68); awaryjnie NumPy.
Wymuszenie: `--backend numpy` albo `--backend numba`.

## Ważne zastrzeżenia
* Parametry oznaczone jako wstępne / założenie są **ilustracyjne i niekalibrowane**; wyniki ilościowe podawać z zastrzeżeniem.
* Progi dawki urazu są dopasowane do liczb z literatury przytoczonych z pamięci (patrz `ETAP2_WDROZENIE.md`) –
  do sprawdzenia w źródłach; model obrażeń nie jest walidowany medycznie.
* Grille i drzewa są rozmieszczone przykładowo.
