# Vektordatenbanken, Ähnlichkeitssuche und RAG-Pipelines

Ein Lernpfad aus fünf Notebooks, um Systeme für Retrieval-Augmented Generation (RAG) von ihrer Retrieval-Grundlage aus aufzubauen. Die Notebooks 01-03 machen Chunking, Vektorähnlichkeit und die Indexierung mit FAISS sichtbar. Die Notebooks 04-05 wenden diese Entscheidungen mit LangChain, trainierten Sentence-Transformers-Embeddings und Qdrant im lokalen Modus an und evaluieren dann denselben Retrieval-Stack.

Alle Notebooks nutzen denselben kleinen Korpus des Kurshandbuchs. Notebook 04 wählt mit `init_chat_model` den nativen Adapter für [Groq](https://console.groq.com/docs), [Mistral](https://docs.mistral.ai/), [OpenRouter](https://openrouter.ai/docs), [Google AI Studio](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api) oder [OpenAI](https://developers.openai.com/api/docs/models/gpt-6-luna) aus. Der Prompt und die Generierungs-Chain bleiben für jeden Anbieter gleich. Ohne Key liefert es ein klar gekennzeichnetes extraktives Beispiel, keine LLM-Antwort. Die trainierten Embeddings und die Vektordatenbank laufen weiterhin lokal.

## Lernziele

Am Ende dieses Repositorys kannst du:

- eine Chunking-Strategie für Dokumente implementieren und ihre Wirkung auf die Retrieval-Qualität und die Belege für die Verankerung erklären.
- einen Vektorindex mit FAISS erstellen und eine Approximate-Nearest-Neighbor-Suche durchführen.
- eine vollständige RAG-Pipeline zusammenstellen, die Embeddings für Dokumente erstellt, Vektoren speichert und abruft und aus abgerufenen Belegen eine Antwort mit Quellenangaben generiert.
- die Retrieval-Qualität mit HitRate@k und MRR evaluieren und dann Fehler diagnostizieren.

## Lernpfad

| Datei / Ordner | Beschreibung |
|---|---|
| [**01 - Chunking für das Retrieval**](01-chunking-for-retrieval.ipynb) | Quelldokumente in Retrieval-Einheiten aufteilen, Optionen für die Überlappung vergleichen und über Belege nachdenken, die an Chunk-Grenzen verloren gehen. |
| [**02 - Embeddings und Ähnlichkeitssuche**](02-embeddings-and-similarity-search.ipynb) | Transparente, normalisierte Embeddings mit NumPy erstellen, die Kosinus-Ähnlichkeit berechnen und Top-k-Ergebnisse des Retrievals untersuchen. |
| [**03 - FAISS und ANN-Indizes**](03-faiss-and-ann-indexes.ipynb) | Exakte und approximative FAISS-Indizes erstellen, abgerufene Vektor-IDs wieder den Metadaten zuordnen und den Trade-off zwischen Treffsicherheit und Geschwindigkeit messen. |
| [**04 - RAG-Pipeline und in Quellen verankerte Generierung**](04-rag-pipeline-and-grounded-generation.ipynb) | Mit LangChain, trainierten MiniLM-Embeddings und Qdrant im lokalen Modus Belege abrufen, einen Prompt für den Anbieter zusammenstellen und Quellenangaben validieren. |
| [**05 - Retrieval-Evaluation**](05-retrieval-evaluation.ipynb) | Chunking-Kandidaten mit demselben MiniLM/Qdrant-Stack vergleichen, HitRate@k und MRR messen und getrennte Validierungsfragen prüfen. |

### Weitere Ordner und Dateien

| Datei / Ordner | Beschreibung |
|---|---|
| [**assets**](assets/) | Abbildungen, auf die das Repository verweist. |
| [**data**](data/) | Korpus des Kurshandbuchs, den alle Notebooks nutzen. |
| [**.env.example**](.env.example) | Template für die Konfiguration der Anbieter. |
| [**pyproject.toml**](pyproject.toml) | Projektkonfiguration und Abhängigkeiten. |
| [**uv.lock**](uv.lock) | Lock-Datei für die Abhängigkeiten. |

## Setup

Verwende [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 oder neuer
und Python 3.13.17 oder ein neueres Patch-Release von 3.13, wie in
[`.python-version`](.python-version) festgelegt.

> [!NOTE]
> In allen Schritten ist Text in spitzen Klammern wie `<repo-name>` ein
  **Platzhalter**. Ersetze ihn samt den Klammern `< >` durch deinen eigenen
  Wert. Aus `cd <repo-name>` wird zum Beispiel `cd mle-vector-databases-rag-pipelines`.

### 1. Repository aus dem Template erstellen

Klick auf GitHub auf **Use this template**.

Beim Erstellen des Repositorys:

- Leg dich selbst als **Owner** fest
- Wähl einen Namen für das Repository
- Deaktiviere **Include all branches**
- Klick auf **Create repository**

> [!IMPORTANT]
> Wenn du zu zweit oder in einer Gruppe arbeitest, erledigt nur **eine Person** diesen Schritt.

---

### 2. Collaborators hinzufügen (nur bei Paar- oder Gruppenarbeit)

Wenn du mit Teammitgliedern arbeitest:

1. Öffne das Repository auf GitHub
2. Geh zu **Settings → Collaborators**
3. Füg deine Teammitglieder als Collaborators hinzu
4. Teil den Link zum Repository mit deinem Team

Die Teammitglieder sollten die Einladung annehmen, bevor sie weitermachen.

---

### 3. Repository klonen

Kopier die SSH-URL über den Button **Code** auf GitHub und führ dann Folgendes aus:

```bash
git clone <copied-ssh-url>
```

Die kopierte SSH-URL hat die Form `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. In den Projektordner wechseln und Abhängigkeiten installieren

Das installiert alle Abhängigkeiten und erstellt eine virtuelle Umgebung in `.venv/`.

```bash
cd <repo-name>
uv sync
```

Die Notebooks 04-05 laden `sentence-transformers/all-MiniLM-L6-v2` bei der ersten Nutzung herunter und verwenden danach den Hugging-Face-Cache wieder. Dafür ist anfangs ein Internetzugang nötig, aber kein API-Key und keine GPU. Qdrant läuft im Arbeitsspeicher, deshalb sind weder Docker noch ein Datenbankkonto nötig; ein Neustart des Kernels baut die kleine Collection neu auf.

---

### 5. Umgebungsvariablen einrichten (optional)

Kopier für eine echte LLM-Generierung in Notebook 04 die Beispieldatei und trag deinen API-Key ein:

```bash
cp .env.example .env
```

Öffne `.env`, setz `LLM_PROVIDER` auf `groq`, `mistral`, `openrouter`, `google` oder `openai` und füg dann den passenden Key hinzu:

- **Groq (primär):** Erstell einen Key unter [console.groq.com/keys](https://console.groq.com/keys) und setz `GROQ_API_KEY`.
- **Mistral (Alternative):** Erstell einen Key nach der [Dokumentation zu den API-Keys von Mistral](https://docs.mistral.ai/admin/security-access/api-keys) und setz `MISTRAL_API_KEY`.
- **OpenRouter (optional):** Setz `OPENROUTER_API_KEY` aus `.env.example`. Das Standardmodell `google/gemma-4-26b-a4b-it:free` nutzt `openrouter/free` als serverseitiges Ersatzmodell, konfigurierbar über `OPENROUTER_FALLBACK_MODEL`. Das Ersatzmodell kann ein anderes kompatibles kostenloses Modell auswählen. Kostenlose Konten teilen sich derzeit [50 Requests pro Tag über alle kostenlosen Modelle](https://openrouter.ai/pricing). Nur der ausgewählte Anbieter wird aufgerufen.
- **Google AI Studio (optional):** Setz `LLM_PROVIDER=google`, `GOOGLE_API_KEY` und `GOOGLE_MODEL=gemma-4-26b-a4b-it` für direkten [Zugriff auf Gemma](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api), unabhängig von OpenRouter. Die [Rate Limits](https://ai.google.dev/gemini-api/docs/rate-limits) der kostenlosen Nutzung unterscheiden sich je nach Projekt und Modell; nutz in der kostenlosen Stufe nur nicht sensible Daten der Aufgaben.
- **OpenAI (optional, kostenpflichtig):** Setz `LLM_PROVIDER=openai`, `OPENAI_API_KEY` und `OPENAI_MODEL=gpt-6-luna` für direkten [Zugriff auf OpenAI](https://developers.openai.com/api/docs/models/gpt-6-luna). Die Nutzung der API ist kostenpflichtig; Reasoning ist deaktiviert, damit die Sampling-Einstellungen kompatibel bleiben.

Alle fünf Notebooks laufen ohne API-Key. Das extraktive Beispiel in Notebook 04 kopiert den besten Beleg mit Quellenangabe; um zu evaluieren, wie ein LLM diesen Beleg nutzt oder auf eine Antwort verzichtet, ist ein echter Generierungsaufruf nötig. Notebook 05 evaluiert das Retrieval, ohne ein LLM aufzurufen.

> [!CAUTION]
> Nimm `.env` nie in einen Commit auf. Git ignoriert die Datei, weil Umgebungsdateien oft Secrets enthalten. Nur `.env.example` mit Platzhalter- oder Standardwerten gehört ins Repository.

---

### 6. Repository in VS Code öffnen

> [!NOTE]
> Achte darauf, VS Code im Stammverzeichnis des Projekts zu öffnen, damit es die von `uv sync` erstellte Umgebung automatisch erkennt.

Starte VS Code im Stammverzeichnis des Projekts:

```bash
code .
```

Öffne dann ein Notebook und wähl die von `uv sync` erstellte Python-Umgebung als Kernel aus.

## Hinweise zur API-Nutzung

- Kostenlose Stufen, Rate Limits, Modellnamen und Abrechnungsregeln der Anbieter können sich ändern. Prüf die Konsole des Anbieters, bevor du Live-Experimente durchführst.

## Tools in der Praxis

Der Lernpfad führt von sichtbarer Mechanik zu einer konkreten Integration:

- **01-03:** Hash-Vektoren mit NumPy machen die Mechanik des Retrievals sichtbar, und FAISS zeigt die exakte und die approximative Suche. Das sind keine trainierten semantischen Embeddings.
- **04-05:** Sentence Transformers liefert gelernte Embeddings, Qdrant speichert Vektoren und Metadaten lokal, und LangChain verbindet die Komponenten. Die lokale Suche im Arbeitsspeicher zeigt weder ein Deployment auf einem Server noch die Skalierbarkeit von ANN.
- **Spätere Erweiterungen:** LlamaIndex ist ein alternatives RAG-Framework. Evaluationsbibliotheken wie Ragas und TruLens erweitern die Prüfungen des Retrievals um die Evaluation von Verankerung und Antwortqualität.
