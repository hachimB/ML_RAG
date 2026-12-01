from dotenv import load_dotenv
import os
from pathlib import Path


load_dotenv(Path(__file__).resolve().parent / ".env")

OLLAMA_BASE_URL = os.environ["OLLAMA_BASE_URL"]
OLLAMA_API_KEY = os.environ["OLLAMA_API_KEY"]
OLLAMA_CLOUD_MODEL = os.environ["OLLAMA_CLOUD_MODEL"]
PGVECTOR_CONNECTION_STRING = os.environ["PGVECTOR_CONNECTION_STRING"]
EMBED_MODEL = os.environ["EMBED_MODEL"]
EMBED_BASE_URL = os.environ["EMBED_BASE_URL"]


PROJECT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_DIR / "RAG_DOCS" 




BOOKS = {
    "ml_tensorflow": DOCS_DIR / "Hands-On_Machine_Learning_with_Scikit-Learn-Keras-and-TensorFlow-2nd-Edition-Aurelien-Geron.pdf",
    "ml_pytorch": DOCS_DIR / "Machine.Learning.with.PyTorch.and.Scikit-Learn.Sebastian.Raschka.Packt.9781801819312.EBooksWorld.ir.pdf",
    "dl": DOCS_DIR / "DL.pdf",
    "maths_for_ml": DOCS_DIR / "maths_for_ml.pdf",
}


BOOK_TITLES = {
    "ml_tensorflow": "Hands-on Machine Learning with Scikit-Learn, Keras & TensorFlow: Aurélien Géron",
    "ml_pytorch": "Machine Learning with PyTorch and Scikit-Learn: Sebastian Raschka, Yuxi (Hayden) Liu, Vahid Mirjalili",
    "dl": "Understanding Deep Learning, Simon J.D. Prince",
    "maths_for_ml": "Mathematics for Machine Learning: Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong",
    }


SKIP_CHAPTERS = [
    "INDEX", "BIBLIOGRAPHY", "REFERENCES", "TABLE OF CONTENTS", "PREFACE", "COPYRIGHT", "COVER", "CONTRIBUTORS", "OTHER BOOKS YOU MAY ENJOY",
    "COLOPHON", "ACKNOWLEDGEMENTS", "FOREWORD", ""
    ]


CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
COLLECTION = "ml_books_v0"
