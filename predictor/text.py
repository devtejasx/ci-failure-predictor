"""Turn a raw CI log into the few lines that describe the failure."""
import re

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TIMESTAMP = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ?")
FAILURE = re.compile(
    r"error|fail|fatal|panic|exception|timed? ?out|timeout|refused|reset by peer|unreachable|not found|denied|killed"
    r"|out of memory|no space|mismatch|assert|expected|received|unable|cannot|could not|✕|×|●", re.I)
NOISE = re.compile(r"\b0 (failed|errors?|failures)\b|--- PASS|^\s*at .*node_modules|continue-on-error|if-no-files-found"
                   r"|^\s*(debug|trace|info|verbose)\b|^\s*[A-Z_]*TIMEOUT[A-Z_]*[:=]|: (false|undefined|null),?$", re.I)
KEEP_NUMBER = re.compile(r"\b(code|status|signal|http|errno|error)([ :=]+)(\d{1,3})\b", re.I)

RULES = re.compile(
    r"timed? ?out|timeout|ECONN|ENOTFOUND|EAI_AGAIN|connection (reset|refused|closed)|reset by peer|network|socket hang up"
    r"|\b(429|502|503|504)\b|rate limit|temporar(y|ily)|no space left|runner has received a shutdown|lost communication"
    r"|download failed|bytes missing|could not resolve|service unavailable|TLS handshake", re.I)


def symptoms(excerpt, last=41):
    """Lines near the error that name a network, timeout or machine problem."""
    return [l for l in excerpt.split("\n")[-last:] if RULES.search(l) and not NOISE.search(l)]


def clean_lines(log):
    return [TIMESTAMP.sub("", ANSI.sub("", line)).rstrip()[:400] for line in log.replace("\r", "").split("\n")]


def failure_excerpt(log, before=40, matches=60):
    """Lines around the first error marker, preceded by earlier lines that look like failures.

    Anything after the error is dropped: cleanup steps say nothing about the cause.
    """
    lines = clean_lines(log)
    end = next((i for i, l in enumerate(lines) if l.startswith("##[error]")), len(lines) - 1)
    stop = end + 1
    while stop < len(lines) and lines[stop].startswith("##[error]"):
        stop += 1
    start = max(0, end - before)
    seen, earlier = set(), []
    for line in reversed(lines[:start]):
        key = re.sub(r"\d+", "", line)
        if key not in seen and FAILURE.search(line) and not NOISE.search(line):
            seen.add(key)
            earlier.append(line)
            if len(earlier) == matches:
                break
    return "\n".join(l for l in earlier[::-1] + lines[start:stop] if l.strip())


def normalize(text):
    """Remove values that identify one run (hashes, ids, dates, attempt numbers) so a model cannot memorise them."""
    text = re.sub(r"https?://\S+", lambda m: " url " + re.sub(r"https?://([^/\s]+).*", r"\1", m.group()) + " ", text)
    text = re.sub(r"\b[0-9a-f]{8}-[0-9a-f-]{27}\b", "<id>", text, flags=re.I)
    text = re.sub(r"\b(?=[a-f]*\d)[0-9a-f]{7,}\b", "<id>", text, flags=re.I)
    text = KEEP_NUMBER.sub(lambda m: m[1] + m[2] + "".join(chr(ord("A") + int(c)) for c in m[3]) + "_num", text)
    return re.sub(r"\d+", "0", text)


def document(job, step, excerpt):
    """Single model input: job and step names, then the normalised excerpt."""
    return f"job {normalize(job or '')}\nstep {normalize(step or 'none')}\n{normalize(excerpt)}"


def numbers(excerpt, seconds, log_bytes):
    lines = excerpt.split("\n")
    return [min(max(seconds or 0, 0), 6 * 3600) / 60, (log_bytes or 0) / 1e6, len(lines),
            sum(bool(FAILURE.search(l)) for l in lines), len(symptoms(excerpt, len(lines)))]


NUMBER_NAMES = ["job minutes", "log size (MB)", "excerpt lines", "failure-like lines", "network/timeout-like lines"]
