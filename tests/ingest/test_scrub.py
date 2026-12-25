"""What scrub() masks before anything is stored, and what it must leave alone."""

from time import perf_counter

import pytest

from mimir.ingest.failures import HOME, clip, home_pattern, scrub


@pytest.mark.parametrize(
    "text, masked",
    [
        ("mail alice@example.com, bob+x@a.example.co.uk.", "mail <email>, <email>."),
        ("Author: Alice <me+git@example.com>", "Author: Alice <<email>>"),
        ("curl -u alice@example.com:pw https://a.com", "curl -u <email>:pw https://a.com"),
        ("ssh root@192.0.2.10 uptime", "ssh root@<ip> uptime"),
        ("read 10.0.0.5:628->198.51.100.7:443: timeout", "read <ip>:628-><ip>:443: timeout"),
        ("HOST=203.0.113.9 ping 10.0.0.5-10.0.0.9.", "HOST=<ip> ping <ip>-<ip>."),
        ("dial 2001:DB8::1: refused, [fe80::1%en0]:443", "dial <ip>: refused, [<ip>%en0]:443"),
        ("fd12:3456::1 2001:db8:0:0:1:2:3:4", "<ip> <ip>"),
        ("Could not resolve host: api.internal", "Could not resolve host: <host>"),
        ("http://db-1.corp:80/x a.shop.svc.cluster.local", "http://<host>:80/x <host>"),
        ("a.shop.svc nas.lan wiki.intranet", "<host> <host> <host>"),
        ("postgres://app:pw@db.internal:5432/x", "postgres://app:***@<host>:5432/x"),
        ("git clone git@git.corp:team/app.git", "git clone git@<host>:team/app.git"),
        ("me@web-1:~$ scp x me@web-2:/srv", "me@<host>:~$ scp x me@<host>:/srv"),
        ("me@Mes-MacBook app % ls", "me@<host> app % ls"),
        ("[me@web-1 ~]$ ls", "[me@<host> ~]$ ls"),
    ],
)
def test_scrub_masks_emails_addresses_and_internal_hosts(text, masked):
    assert scrub(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "git clone git@github.com:org/repo.git git@gitlab.com:a/b/c me@git.example.com:a/b.git",
        "git clone ssh://git@github.com:22/org/repo https://alice@bitbucket.org/team/repo.git",
        "git clone https://$TOKEN@github.com/org/repo git@github.com-work:org/repo",
        "git config url.git@github.com:.insteadOf https://github.com/",
        "git@github.com: Permission denied (publickey).",  # not a person, and the host matters
        "npm i @types/node @types/node@20.1.0 next@15.0.0-canary.x a@next.rc1 b@file:/srv/b",
        '@app.route("/x") @pytest.fixture',
        "+@pytest.fixture 99-@pytest.fixture",
        r'{"code": "\n@pytest.fixture\ndef f(): q@self.key.mean()"}',
        "uses: actions/checkout@v4.2.1, icon@2x.png, wg-quick@wg0.service",
        "localhost:80 me@localhost:/tmp 127.0.0.1:5432 0.0.0.0:80 255.255.255.0",
        "v1.2.3.4 version 1.2.3.4 Version: 1.2.3.4 X_VERSION=1.2.3.4 1.3.6.1.4.1",
        "pkg==1.2.3.4 pkg>=1.2.3.4 pkg-1.2.3.4.tar.gz img:1.2.3.4-slim 0.8.7.3 Chrome/120.0.0.0",
        "https://github.com/a/b https://pypi.org/simple",
        "xs[1::2] a::b ::1 12:34:56 2026:10:22:13",
        "http://host.docker.internal:80 StatusCode.INTERNAL err.internal(x) p.internal",
        "self.local this.internal jdk.internal.misc No module named 'config.settings.local'",
        ".env.local /etc/rc.local compose.local.yml",
        "recall@5 45 % of hit@k 90 % of @bob 50 % of stash@{0} plugin@market",
    ],
)
def test_scrub_leaves_what_only_looks_personal(text):
    assert scrub(text) == text


@pytest.mark.parametrize("line", ["a" * 20_000, "token" * 400, "a." * 10_000])
def test_scrub_stays_fast_on_one_long_line(line):
    start = perf_counter()
    scrub(line)
    assert perf_counter() - start < 1  # milliseconds, unless a pattern rescans the line


def test_clip_drops_half_a_word_unless_it_is_long():
    assert clip("mail alice@example.com", 30) == "mail alice@example.com"
    assert clip("mail alice@example.com", 12) == "mail"
    url = "https://example.com/" + "a" * 100
    assert clip(f"GET {url}", 90) == f"GET {url}"[:90]


@pytest.mark.skipif(not HOME, reason="the home folder is the root folder")
def test_scrub_shortens_the_home_folder():
    assert scrub(f"cd: no such file or directory: {HOME}/app") == (
        "cd: no such file or directory: ~/app"
    )


@pytest.mark.parametrize(
    "home, text, masked",
    [
        ("/home/me", "cd /home/me/app", "cd ~/app"),
        ("/home/me", "ls /x/.claude/projects/-home-me-app", "ls /x/.claude/projects/~-app"),
        ("/home/me", "/home/me2/app /mnt/home/me/app", "/home/me2/app /mnt/home/me/app"),
        ("/root", "pip install --root /srv", "pip install --root /srv"),
        (r"C:\Users\me", r"cd c:\Users\me\app", r"cd ~\app"),
        (r"C:\Users\me", r"C:\\Users\\me\\app", r"~\\app"),  # in JSON
        (r"C:\Users\me", "C:/Users/me/app /c/Users/me/app", "~/app ~/app"),  # then Git Bash
        ("/home/josé", r"/home/josé/app /home/jos\u00e9/app", "~/app ~/app"),  # then in JSON
        (r"C:\Users\José", r"C:\\Users\\Jos\u00e9\\app", r"~\\app"),
    ],
)
def test_the_home_folder_is_found_however_it_is_written(home, text, masked):
    assert home_pattern(home).sub("~", text) == masked
