LOCAL DEPLOYMENT — STANDARD COURSE Q&A RAG

YOUR TARGET FOLDER
C:\Users\Tawfik\Downloads\trae\q&a

IMPORTANT
The extracted .faiss and .json files are the vector indexes and metadata.
They are not the embedding-model or language-model weights. The required
models will be downloaded automatically from Hugging Face on the first run.

FILES THAT MUST ALREADY EXIST
- computational_data_science.faiss
- computational_data_science_map.json
- course_chunks.json
- database_systems.faiss
- database_systems_map.json
- python_programming.faiss
- python_programming_map.json
- rag_config.json
- run_summary.json

COPY THESE DEPLOYMENT FILES INTO THE SAME FOLDER
- app.py
- requirements.txt
- 1_setup.bat
- 2_run_app.bat
- download_models.py
- optional_download_models.bat

FIRST-TIME SETUP
1. Install 64-bit Python 3.11.
2. During installation, enable "Add Python to PATH".
3. Double-click 1_setup.bat.
4. Wait until all packages finish installing.
5. Optionally double-click optional_download_models.bat to download both
   models before starting the app.
6. Double-click 2_run_app.bat.
7. Your browser should open at:
   http://localhost:8501

NORMAL DAILY USE
- Double-click 2_run_app.bat.
- Keep the black command window open.
- To stop the server, close the window or press Ctrl+C.

FIRST MODEL DOWNLOAD
The first question with "Use Qwen2.5 local LLM" enabled downloads:
- sentence-transformers/multi-qa-MiniLM-L6-cos-v1
- Qwen/Qwen2.5-1.5B-Instruct

After downloading, the models are cached and can be used offline.

LOW-MEMORY OPTION
If the language model is slow or your computer runs out of memory:
- Uncheck "Use Qwen2.5 local LLM" in the sidebar.
- Retrieval and grounded extractive answers will still work.

PUBLIC DEPLOYMENT
This package runs locally. Public internet deployment needs a server or cloud
platform and the FAISS/JSON files must be uploaded with the app.
