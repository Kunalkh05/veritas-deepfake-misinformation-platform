"""Read only the research collection. Local page search, no network or pip."""
from pathlib import Path
import argparse, csv, hashlib, json, os, re, shutil, sqlite3, subprocess, tempfile

ROOT = Path(__file__).resolve().parent
DB = ROOT / ".local" / "pages.sqlite"
CAT = ROOT / "research" / "sources.json"
def load():
    records = json.loads(CAT.read_text(encoding="utf-8"))
    if len(records) != 112 or len({r['id'] for r in records}) != len(records):
        raise ValueError("Research catalogue missing IDs or duplicated.")
    return records

def extract(pdf):
    out = subprocess.run(["pdftotext", "-enc", "UTF-8", "-layout", str(pdf), "-"],
                         capture_output=True, check=True, timeout=120)
    pages = out.stdout.decode("utf-8").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    # Keep embedded font controls out of terminal output and FTS tokenization.
    return [re.sub(r"[ \t]+", " ", re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", p.strip())) for p in pages]

def index(base):
    if not shutil.which("pdftotext"):
        raise SystemExit("pdftotext missing. The supplied screening catalogue still works.")
    base = base.resolve()
    DB.parent.mkdir(exist_ok=True,mode=0o700)
    manifest = [r for r in load() if r.get("file")]
    folder = base / "Deepfake-65-Papers"
    with tempfile.TemporaryDirectory(dir=DB.parent) as tmp:
        scratch = Path(tmp) / 'new.db'
        con = sqlite3.connect(scratch)
        con.execute("CREATE VIRTUAL TABLE pages USING fts5(id UNINDEXED, page UNINDEXED, body)")
        total = 0
        for rec in manifest:
            file = (folder / rec["file"]).resolve()
            if not file.is_relative_to(folder.resolve()):
                raise ValueError("Invalid paper path")
            with file.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != rec['sha256']:
                    raise ValueError(f"Unexpected PDF content for {rec['id']}. Original files unchanged.")
            pages = extract(file)
            if len(pages) != rec["pages"]:
                raise ValueError("Page mismatch " + rec["id"])
            total += len(pages)
            con.executemany("INSERT INTO pages VALUES(?,?,?)", [(rec["id"],n,p) for n,p in enumerate(pages,1)])
        if (len(manifest),total) != (65,1023):
            raise ValueError("Unexpected collection size")
        for name,file in [('GUIDE','Deepfake-65-Study-Guide.pdf'),('UPDATE','Deepfake-Research-Update.pdf')]:
            if (base/file).is_file():
                con.executemany("INSERT INTO pages VALUES(?,?,?)",[(name,n,p) for n,p in enumerate(extract(base/file),1)])
        con.commit()
        con.close()
        os.replace(scratch,DB)
    print("Indexed 65 matching PDFs, 1023 original pages. Local use only.")
def connect():
    if not DB.exists():
        raise SystemExit("No local pages. Run python3 papers.py index or use python3 papers.py note S43.")
    return sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='action',required=True)
    cmd.add_parser("index").add_argument("folder",nargs='?',type=Path,default=ROOT.parent)
    cmd.add_parser("note").add_argument("ids",nargs='+')
    p=cmd.add_parser("page")
    p.add_argument("id")
    p.add_argument("number",type=int)
    p=cmd.add_parser("find")
    p.add_argument("words",nargs='+')
    p.add_argument("--id")
    cmd.add_parser("status")
    args=parser.parse_args()
    if args.action=="index": index(args.folder)
    elif args.action=="note":
        items={r['id']:r for r in load()}
        for i in args.ids:
            if i not in items: parser.error("Unknown ID " + i)
            print(json.dumps(items[i],ensure_ascii=False,indent=2))
    elif args.action=="status":
        print(len(load()),"source records (including 2 abstract leads)")
        if DB.exists():
            print(connect().execute("select count(distinct id),count(*) from pages where id like 'S%'").fetchone(),"paper count, page count")
        else: print("Notes only. No local page index.")
    elif args.action=="page":
        row=connect().execute("select body from pages where id=? and page=?",(args.id,args.number)).fetchone()
        if row is None: parser.error("Page absent")
        print(row[0])
    else:
        terms=re.findall(r"\w+"," ".join(args.words))
        if not terms: parser.error("Specify words")
        q=' AND '.join('"'+t+'"' for t in terms)
        for i,n,hit in connect().execute("""select id,page,snippet(pages,2,'[',']',' … ',38)
             from pages where pages match ? and (? is null or id=?) order by rank limit 12""",(q,args.id,args.id)):
            print(f"{i} p.{n}",hit.replace("\n"," "))
if __name__=="__main__": main()
