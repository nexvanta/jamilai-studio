from youtube_transcript_api import YouTubeTranscriptApi
import datetime
import sqlite3
import hashlib
import secrets
import os
import re
import random
import urllib.parse
import requests
import chromadb
import ollama
from ddgs import DDGS
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont

# ১. কনফিগারেশন
CHAT_MODEL = "qwen2.5:3b"   # অথবা "qwen2.5:7b"
VISION_MODEL = "moondream"
EMBED_MODEL = "nomic-embed-text"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "pdf_docs"
LOGOS_DIR = "./generated_logos"

os.makedirs(LOGOS_DIR, exist_ok=True)

# --- Auth & Database Setup ---
DB_FILE = "./users.db"
ACTIVE_TOKENS = {}  # {token: username}

def init_auth_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_auth_db()

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

app = FastAPI(
    title="JamilAI Studio API",
    description="Ollama + ChromaDB + Web Search + Cloud AI Image Studio + Vision + Media Library + YouTube Summarizer",
    version="2.5.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/logos", StaticFiles(directory=LOGOS_DIR), name="logos")

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME)

class ChatRequest(BaseModel):
    prompt: str
    max_steps: int = 3
    image_base64: str | None = None

class ChatResponse(BaseModel):
    answer: str
    tools_used: list[str]
    db_chunks: int

# ২. আগের সব টুলস + YouTube Summarizer
def get_current_time():
    return datetime.datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")

def calculate_math(expression: str):
    try:
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Invalid characters."
        return str(eval(expression))
    except Exception as e:
        return f"Calculation Error: {e}"

def search_pdf_docs(query: str):
    if collection.count() == 0:
        return "No documents found in ChromaDB."
    q_embedding = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    results = collection.query(query_embeddings=[q_embedding], n_results=5)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    return "\n\n".join(
        f"[{meta.get('source', 'sample.pdf')} - Page {meta.get('page', '?')}]: {doc}"
        for doc, meta in zip(docs, metas)
    )

def web_search(query: str):
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No web results found."
        return "\n\n".join(
            f"Title: {r['title']}\nSummary: {r['body']}\nSource: {r['href']}"
            for r in results
        )
    except Exception as e:
        return f"Web search error: {e}"

def get_youtube_transcript(url: str):
    """YouTube ভিডিওর লিংক থেকে ট্রান্সক্রিপ্ট (সাবটাইটেল/কথাগুলো) বের করে আনে।"""
    try:
        video_id = None
        if "v=" in url:
            video_id = url.split("v=")[1].split("&")[0]
        elif "youtu.be/" in url:
            video_id = url.split("youtu.be/")[1].split("?")[0]
        if not video_id:
            return "Error: Valid YouTube video ID not found."

        api = YouTubeTranscriptApi()
        transcript_list = api.fetch(video_id, languages=["bn", "en", "en-US", "hi"])
        full_text = " ".join([item.text for item in transcript_list])
        return full_text[:6000]
    except Exception as e:
        return f"YouTube transcript error (ভিডিওতে হয়তো সাবটাইটেল/CC চালু নেই): {e}"

# ৩. আপডেটেড Cloud AI Image Generator (Text-free AI Artwork + Accurate Pillow Text Overlay)
def generate_ai_image(
    prompt: str,
    company_name: str = "",
    slogan: str = "",
    width: int = 1024,
    height: int = 600
):
    """
    AI দিয়ে ক্লিন, টেক্সট-মুক্ত ইউনিক আর্টওয়ার্ক তৈরি করে, তারপর company_name দিলে
    Pillow দিয়ে তার ওপর ১০০% নির্ভুল ফন্টে কোম্পানির নাম ও স্লোগান বসিয়ে দেয়।
    """
    try:
        width = max(256, min(int(width), 1920))
        height = max(256, min(int(height), 1920))
        if "banner" in prompt.lower() and width == height:
            width, height = 1200, 400
        clean_prompt = (
            f"{prompt}, minimal clean vector design, flat centered icon, "
            "uncluttered background, NO TEXT, NO LETTERS, NO WATERMARK"
        )
        encoded_prompt = urllib.parse.quote(clean_prompt)
        seed = random.randint(10000, 999999)
        api_url = (
            f"https://image.pollinations.ai/prompt/{encoded_prompt}"
            f"?width={width}&height={height}&seed={seed}&nologo=true&model=flux"
        )

        response = requests.get(api_url, timeout=60)
        if response.status_code != 200:
            return f"AI Image API Error: Status code {response.status_code}"

        filename = f"ai_design_{seed}.png"
        output_path = os.path.join(LOGOS_DIR, filename)

        with open(output_path, "wb") as f:
            f.write(response.content)

        if company_name:
            img = Image.open(output_path).convert("RGBA")

            bar_height = int(height * 0.18)
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle(
                [0, height - bar_height, width, height],
                fill=(10, 15, 25, 210)
            )
            img = Image.alpha_composite(img, overlay)
            draw = ImageDraw.Draw(img)

            try:
                font_title = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                    int(height * 0.055)
                )
                font_slogan = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                    int(height * 0.028)
                )
            except Exception:
                font_title = font_slogan = ImageFont.load_default()

            text_y = height - (bar_height // 2) - (14 if slogan else 0)
            draw.text((width // 2, text_y), company_name, fill="#FFFFFF", font=font_title, anchor="mm")
            if slogan:
                draw.text(
                    (width // 2, text_y + int(height * 0.05)),
                    slogan,
                    fill="#4ADE80",
                    font=font_slogan,
                    anchor="mm"
                )

            img.convert("RGB").save(output_path, "PNG")

        image_url = f"http://127.0.0.1:8000/logos/{filename}"
        return f"AI Design successfully created! URL: {image_url}"
    except Exception as e:
        return f"AI Image Generation Error: {e}"

# ৪. ব্যাকআপ লোকাল সিম্পল লোগো জেনারেটর (Pillow)
def generate_logo(
    company_name: str,
    slogan: str = "Quality & Trust",
    primary_color: str = "#1E3A8A",
    secondary_color: str = "#38BDF8"
):
    try:
        img = Image.new("RGBA", (800, 800), (11, 15, 25, 255))
        draw = ImageDraw.Draw(img)
        draw.ellipse([250, 100, 550, 400], outline=secondary_color, width=6)
        draw.ellipse([270, 120, 530, 380], fill=primary_color)

        clean_name = company_name.replace("M/s", "").replace("M/S", "").strip()
        initials = "".join([w[0].upper() for w in clean_name.split() if w])[:2] or "LG"

        try:
            font_initials = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 100)
            font_name = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 46)
            font_slogan = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
        except Exception:
            font_initials = font_name = font_slogan = ImageFont.load_default()

        draw.text((400, 250), initials, fill="#FFFFFF", font=font_initials, anchor="mm")
        draw.text((400, 480), company_name, fill="#F1F5F9", font=font_name, anchor="mm")
        if slogan:
            draw.text((400, 540), slogan.upper(), fill=secondary_color, font=font_slogan, anchor="mm")

        safe_name = re.sub(r"[^a-zA-Z0-9_]+", "_", company_name.lower()).strip("_")
        filename = f"{safe_name}_logo.png"
        output_path = os.path.join(LOGOS_DIR, filename)
        img.save(output_path)

        logo_url = f"http://127.0.0.1:8000/logos/{filename}"
        return f"Logo successfully created! URL: {logo_url}"
    except Exception as e:
        return f"Logo Generation Error: {e}"

# ৫. Tool Schemas
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current local date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_math",
            "description": "Calculate a mathematical expression like '125 * 48'.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_pdf_docs",
            "description": "Search internal uploaded PDFs and company_info.txt ONLY when explicitly asked about uploaded files, company policy, or nexvanta.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the internet ONLY for live news, weather, current events, real-time prices, or latest facts. Always use an English search query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query strictly in English."}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_youtube_transcript",
            "description": "Fetch the transcript/captions of a YouTube video URL ONLY when the user provides a youtube.com or youtu.be link and asks to summarize or explain it.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_ai_image",
            "description": "Generate a high-quality unique AI logo, banner, flyer, or image ONLY when the user explicitly asks to create, design, draw, or generate an image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed English visual description ONLY (icons, style, colors, theme). Do NOT ask for text inside the prompt."
                    },
                    "company_name": {
                        "type": "string",
                        "description": "Exact company name to write clearly on the image, e.g., 'M/S Jamil Traders'."
                    },
                    "slogan": {
                        "type": "string",
                        "description": "Optional tagline, e.g., 'Fertilizer & Pesticides'."
                    },
                    "width": {
                        "type": "integer",
                        "description": "Width in pixels (e.g., 1024 for logo, 1200 for banner, 800 for flyer)."
                    },
                    "height": {
                        "type": "integer",
                        "description": "Height in pixels (e.g., 1024 for logo, 400 or 600 for banner, 1200 for flyer)."
                    }
                },
                "required": ["prompt"]
            }
        }
    }
]

available_functions = {
    "get_current_time": get_current_time,
    "calculate_math": calculate_math,
    "search_pdf_docs": search_pdf_docs,
    "web_search": web_search,
    "get_youtube_transcript": get_youtube_transcript,
    "generate_ai_image": generate_ai_image,
    "generate_logo": generate_logo
}

# --- Auth Endpoints ---
@app.post("/register")
def register_user(req: RegisterRequest):
    if len(req.password) < 4:
        raise HTTPException(status_code=400, detail="পাসওয়ার্ড কমপক্ষে ৪ অক্ষরের হতে হবে।")
    
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (req.username.strip(), req.email.strip().lower(), hash_password(req.password), datetime.datetime.now().isoformat())
        )
        conn.commit()
        return {"message": "রেজিস্ট্রেশন সফল হয়েছে! এখন লগইন করুন।"}
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="এই ইউজারনেম বা ইমেইল দিয়ে আগেই অ্যাকাউন্ট খোলা হয়েছে।")
    finally:
        conn.close()

@app.post("/login")
def login_user(req: LoginRequest):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT username, password_hash FROM users WHERE email = ?",
        (req.email.strip().lower(),)
    )
    user = cursor.fetchone()
    conn.close()

    if not user or user[1] != hash_password(req.password):
        raise HTTPException(status_code=401, detail="ভুল ইমেইল অথবা পাসওয়ার্ড!")

    token = secrets.token_hex(32)
    ACTIVE_TOKENS[token] = user[0]
    return {
        "message": "লগইন সফল হয়েছে!",
        "token": token,
        "username": user[0]
    }

# ৬. API Endpoints
@app.get("/")
def health_check():
    return {
        "status": "online",
        "model": CHAT_MODEL,
        "vision_model": VISION_MODEL,
        "db_chunks": collection.count(),
        "web_search": "enabled",
        "ai_image_studio": "enabled",
        "media_library": "enabled",
        "youtube_summarizer": "enabled"
    }

# --- Media Library Endpoints ---
@app.get("/media")
def list_media():
    """generated_logos ফোল্ডারের সব ইমেজের তালিকা রিটার্ন করে (নতুনগুলো আগে)"""
    files = []
    allowed_ext = (".png", ".jpg", ".jpeg", ".webp")
    for fname in os.listdir(LOGOS_DIR):
        if fname.lower().endswith(allowed_ext):
            fpath = os.path.join(LOGOS_DIR, fname)
            stat = os.stat(fpath)
            files.append({
                "filename": fname,
                "url": f"http://127.0.0.1:8000/logos/{fname}",
                "size_kb": round(stat.st_size / 1024, 1),
                "created_at": datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %I:%M %p"),
                "timestamp": stat.st_mtime
            })
    files.sort(key=lambda x: x["timestamp"], reverse=True)
    return {"media": files}

@app.delete("/media/{filename}")
def delete_media(filename: str):
    """নির্দিষ্ট একটি ইমেজ ডিলিট করে"""
    safe_name = os.path.basename(filename)
    fpath = os.path.join(LOGOS_DIR, safe_name)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="ফাইলটি পাওয়া যায়নি।")
    os.remove(fpath)
    return {"message": "ইমেজটি সফলভাবে ডিলিট করা হয়েছে।"}

@app.post("/ask", response_model=ChatResponse)
def ask_agent(request: ChatRequest):
    if request.image_base64:
        try:
            vision_res = ollama.chat(
                model=VISION_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": request.prompt or "Describe this image in detail.",
                        "images": [request.image_base64]
                    }
                ]
            )
            return ChatResponse(
                answer=vision_res["message"]["content"],
                tools_used=[f"vision_analysis({VISION_MODEL})"],
                db_chunks=collection.count()
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Vision Error: {e}")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a versatile, expert AI Assistant and Multi-Industry Consultant with access to live tools.\n"
                "- LANGUAGE RULE: You understand English, Bengali (বাংলা), and Banglish (Bengali written in English letters). "
                "If the user writes in Bengali/Banglish or says 'banglai bolo' / 'bangla vasai likho', ALWAYS reply clearly in natural Bengali script (বাংলা).\n"
                "- MULTI-INDUSTRY & GENERAL KNOWLEDGE RULE: For questions about ANY industry (e.g., E-commerce, Textile/Garments, Real Estate, Healthcare, Agriculture, Finance, SaaS, ERP, Marketing, Education, SEO) or general topics, answer DIRECTLY using your own knowledge with structured points, practical examples, and actionable insights. DO NOT call `search_pdf_docs`, `web_search`, or `generate_ai_image`.\n"
                "- TOOL RULES (STRICT):\n"
                "  1. Call `generate_ai_image` ONLY when the user explicitly asks to create, design, draw, or generate a logo, banner, flyer, brochure, letterhead, or image. Put ONLY visual elements (icons, colors, style) in `prompt` — NEVER ask for text inside `prompt`. Pass the exact brand name into `company_name` and optional tagline into `slogan`. Always include the exact returned URL (`http://127.0.0.1:8000/logos/...`) in your final answer.\n"
                "  2. Call `search_pdf_docs` ONLY when the user explicitly asks about 'my PDF', 'company policy', 'uploaded file', or 'our company/nexvanta'.\n"
                "  3. Call `web_search` ONLY for live weather, today's news, current events, real-time prices, or latest facts. ALWAYS write the search query in clear English (NEVER in Banglish or Bengali).\n"
                "  4. Call `calculate_math` for math calculations.\n"
                "  5. Call `get_current_time` for current date or time.\n"
                "  6. Call `get_youtube_transcript` whenever the user pastes a YouTube URL (`youtube.com` or `youtu.be`) and asks to summarize or explain the video."
            )
        },
        {"role": "user", "content": request.prompt}
    ]
    tools_used = []

    try:
        for _ in range(request.max_steps):
            response = ollama.chat(
                model=CHAT_MODEL,
                messages=messages,
                tools=tools,
                keep_alive="30m",
                options={
                    "num_predict": 500,
                    "temperature": 0.2,
                    "num_ctx": 4096
                }
            )
            message = response["message"]
            messages.append(message)

            if not message.get("tool_calls"):
                ans = (message.get("content") or "").strip()
                if not ans:
                    ans = "দুঃখিত, এই মুহূর্তে উত্তর তৈরি করা যায়নি। অনুগ্রহ করে প্রশ্নটি আরেকবার চেষ্টা করুন।"
                return ChatResponse(
                    answer=ans,
                    tools_used=tools_used,
                    db_chunks=collection.count()
                )

            for tool in message["tool_calls"]:
                func_name = tool["function"]["name"]
                args = tool["function"]["arguments"]

                if func_name == "generate_ai_image":
                    if any(k in request.prompt.lower() for k in ["banner", "ব্যানার"]):
                        args["width"], args["height"] = 1200, 400

                tools_used.append(f"{func_name}({args})")
                func = available_functions.get(func_name)
                result = func(**args) if func else f"Unknown tool: {func_name}"
                messages.append({"role": "tool", "content": str(result)})

        return ChatResponse(
            answer="Max agent steps reached before a final answer.",
            tools_used=tools_used,
            db_chunks=collection.count()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    from fastapi.responses import FileResponse

@app.get("/app")
def serve_chat():
    return FileResponse("chat.html")

@app.get("/login")
def serve_login():
    return FileResponse("login.html")