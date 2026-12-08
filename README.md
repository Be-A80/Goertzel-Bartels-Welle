# Goertzel-Bartels-Welle

Zyklus-Scanner für Kryptowährungen (Kraken) sowie Aktien und Indizes (Yahoo Finance) als Streamlit-App.
Die App sucht im Kursverlauf nach wiederkehrenden Zyklen, prüft sie statistisch und schreibt sie als
Welle in die Zukunft fort.

> ⚠️ Kein Anlagerat. Die App ist ein Analyse- und Lernwerkzeug. Zyklen in Finanzmärkten sind
> meist schwach und instabil – die eingebauten Tests sind dazu da, das sichtbar zu machen.

## Funktionen

- **HP-Filter** trennt Trend und Zyklus (Log-Preise). λ wird automatisch aus der längsten gesuchten
  Zykluslänge gewählt, damit lange Zyklen nicht weggefiltert werden.
- **Goertzel-Spektrum** misst Amplitude und Phase jeder Zykluslänge.
- **Bartels-Test** prüft, ob Amplitude und Phase über mehrere Durchläufe stabil sind – **korrigiert für
  Mehrfachtests**, weil viele Perioden gleichzeitig getestet werden.
- **Zufallsvergleich**: Die Renditen werden gemischt und der Scanner erneut ausgeführt. Der p-Wert zeigt,
  wie oft Zufall einen ebenso „echten“ Zyklus erzeugt.
- **Stabilitäts-Tab**: Der Scanner läuft für mehrere Fensterlängen (z. B. 120–400 Kerzen). Eine Heatmap
  zeigt, bei welchen Zykluslängen die Echtheit über alle Fenster hoch bleibt. Eine Tabelle stuft die Zyklen
  als robust, teilweise oder instabil ein. So vermeidet man, das Fenster so lange zu verstellen, bis
  zufällig ein hoher Wert erscheint.
- **Projektion** aus Trend + Summenwelle der signifikanten Zyklen.
- **Dynamischer cRSI** mit Länge = halbe dominante Periode und gleitenden 15/85-%-Bändern.
- **Replay-Modus**: Analyse zu einem früheren Stichtag, danach Vergleich mit dem echten Verlauf.
- **Walk-forward-Backtest** mit Konfidenzintervall, Binomialtest und Vergleich gegen „Immer Long“ und Momentum.
- **Multi-Asset-Scanner** für eine Liste von Coins oder Aktien.

## Installation

```bash
git clone https://github.com/<dein-name>/Goertzel-Bartels-Welle.git
cd Goertzel-Bartels-Welle
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Die Tests laufen ohne Internet mit synthetischen Daten. Sie prüfen u. a., dass

- der HP-Filter mit der Lehrbuch-Lösung übereinstimmt,
- Goertzel Amplitude und Phase einer bekannten Welle korrekt trifft,
- der Scanner in reinen Zufallsreihen nur selten (≤ 10 %) einen „echten“ Zyklus meldet,
  einen verrauschten echten Zyklus aber findet und richtig fortschreibt,
- im Replay keine Kerze verwendet wird, die erst nach dem Stichtag schließt,
- der Backtest nur Vergangenheitsdaten nutzt,
- die App startet, Fehler anzeigt und veraltete Backtest-Ergebnisse nicht unter neuen Einstellungen zeigt.

Ein GitHub-Actions-Workflow (`.github/workflows/tests.yml`) führt die Tests bei jedem Push aus.

## Projektstruktur

```
app.py                 Streamlit-Oberfläche
cycles/dsp.py          HP-Filter, Goertzel, Bartels, Zufallsvergleich, Projektion, cRSI
cycles/data.py         Datenabruf, Kerzen-Endzeiten, Aggregation auf Timeframes
cycles/backtest.py     Walk-forward-Backtest und Statistik
tests/                 pytest-Tests
```

## Hinweise zu den Daten

- Der Index jeder Kerze ist ihre **Eröffnungszeit**; zusätzlich wird `BarEnd` gespeichert. Analysiert werden
  nur Kerzen mit `BarEnd <= Stichtag`. Im Live-Modus fällt dadurch die noch laufende Kerze weg.
- Kraken liefert maximal 720 Kerzen pro Intervall. Für **1M** auf Krypto sind das nur ca. 24 Monatskerzen.
- Yahoo liefert 1-Minuten-Daten nur für 7 Tage, 5–30 Minuten für 60 Tage und Stundendaten für 730 Tage.
- 2h/4h für Aktien werden **innerhalb eines Handelstags** gebildet (keine Kerzen über Nacht).
  2d/3d für Aktien zählen Handelstage ab einem festen Anker, damit die Kerzengrenzen stabil bleiben.

## Änderungen gegenüber Hurst-Ehlers-Pro

1. **HP-Filter-Bug behoben:** `sparse.spdiags` schnitt die letzten Zeilen der Differenzmatrix ab, der Trend
   fiel am aktuellen Rand Richtung 0. Dadurch waren Zykluserkennung und Projektion praktisch zufällig.
2. **Mehrfachtest-Korrektur im Bartels-Test:** Vorher meldete die App in reinen Zufallsreihen fast immer
   einen „statistisch echten“ Zyklus; jetzt in ca. 2 % der Fälle.
3. **Zufallsvergleich** (Surrogat-Test) als zusätzliche, verteilungsfreie Prüfung.
4. **Kein Look-ahead im Replay:** Filter nach Kerzen-Ende statt Kerzen-Beginn; laufende Kerzen werden ignoriert.
5. **Automatisches HP-λ** passend zur maximalen Zykluslänge, mit Warnung bei zu kleinem λ.
6. **Backtest:** mehr Stichtage, Konfidenzintervall, Binomialtest, Vergleichsstrategien; nur Daten bis zum Stichtag.
7. **Veraltete Ergebnisse** von Backtest/Scanner werden nach Änderung der Einstellungen nicht mehr angezeigt.
8. **Verständliche Fehlermeldungen** statt stiller `except: return None`.
9. **Stabilitäts-Tab** zum Vergleich mehrerer Analyse-Fenster.
10. **Aufteilung in Module**, Tests, CI, angepinnte Mindestversionen.
