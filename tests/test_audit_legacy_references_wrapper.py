"""A wrapper that only passes the audited path to the audit is not a live reference (#355).

`_ancestor_pids()` puts the invoking process in `CMDLINE_EXEMPT_PIDS`, but the exemption still
required the ancestor's command line to contain the audit script name. A gate script invoked as
`sh /opt/gate.sh --path /srv/old` therefore kept `/srv/old` on its own command line and was
reported as a live reference even though its content only runs the audit with that argument.

The exemption is deliberately narrow: an ancestor without the audit name is exempt only when its
argv is unambiguously an audit CLI invocation, i.e. every occurrence of the audited path is the
value of one of the audit's own path options (`--path`, `--cron-dir`, …) and every other token is
a plain program/script token or a recognized audit option. Any wrapper option, shell flag, inline
code, config, unrecognized launcher or positional path is reported fail-safe; the ancestor cwd
check is untouched.
"""

import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import audit_legacy_references as audit  # noqa: E402

NEEDLE = "/srv/old-checkout"


def _proc_entry(tmp_path: Path, pid: int, cmdline: list[str] | None, cwd=None) -> Path:
    proc = tmp_path / "proc"
    entry = proc / str(pid)
    entry.mkdir(parents=True)
    if cmdline is not None:
        (entry / "cmdline").write_bytes(b"\x00".join(part.encode() for part in cmdline) + b"\x00")
    if cwd is not None:
        os.symlink(str(cwd), entry / "cwd")
    return proc


def _ancestor_proc(tmp_path: Path, cmdline: list[str], cwd=None) -> Path:
    return _proc_entry(tmp_path, os.getppid(), cmdline, cwd=cwd)


def test_a_wrapper_that_only_passes_the_path_to_the_audit_is_not_reported(tmp_path):
    """`sh /opt/gate.sh --path /srv/old` is our own invoker, not a live reference."""
    proc = _ancestor_proc(tmp_path, ["sh", "/opt/gate.sh", "--path", NEEDLE])

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_wrapper_argument_with_an_equals_sign_is_not_reported(tmp_path):
    proc = _ancestor_proc(tmp_path, ["sh", "/opt/gate.sh", f"--path={NEEDLE}"])

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_wrapper_around_the_audit_under_timeout_is_not_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["timeout", "600", "sh", "/opt/gate.sh", "--path", NEEDLE]
    )

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_wrapper_launched_through_env_is_not_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["env", "GATE_MODE=1", "sh", "/opt/gate.sh", "--path", NEEDLE]
    )

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_wrapper_with_a_long_value_option_is_reported(tmp_path):
    """`sudo --user root sh /opt/gate.sh --path /srv/old`: wrapper options are not audit options."""
    proc = _ancestor_proc(
        tmp_path,
        ["sudo", "--user", "root", "sh", "/opt/gate.sh", "--path", NEEDLE],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_wrapper_with_an_attached_short_option_is_still_reported(tmp_path):
    """`sudo -D/srv/old/... sh ...` selects a working directory inside the audited tree."""
    proc = _ancestor_proc(
        tmp_path,
        ["sudo", f"-D{NEEDLE}", "sh", "/opt/gate.sh", "--path", NEEDLE],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_wrapper_selected_cwd_resolves_the_relative_script(tmp_path):
    """`sudo -D /srv sh old-checkout/supervisor.sh` runs inside `/srv`, not the ancestor cwd."""
    proc = _ancestor_proc(
        tmp_path,
        ["sudo", "-D", "/srv", "sh", "old-checkout/supervisor.sh", "--path", NEEDLE],
        cwd="/tmp",
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_env_selected_cwd_resolves_the_relative_script(tmp_path):
    proc = _ancestor_proc(
        tmp_path,
        ["env", "-C", "/srv", "sh", "old-checkout/supervisor.sh", "--path", NEEDLE],
        cwd="/tmp",
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_wrapper_selected_cwd_with_forwarding_script_is_reported(tmp_path):
    """`sudo -D` is a wrapper option, so the invocation is not unambiguously forwarding."""
    proc = _ancestor_proc(
        tmp_path,
        ["sudo", "-D", "/srv", "sh", "/opt/gate.sh", "--path", NEEDLE],
        cwd="/tmp",
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_inline_wrapper_invoking_the_audit_is_not_reported(tmp_path):
    """`sh -c 'python3 scripts/audit_legacy_references.py "$@"' sh --path …` names the audit."""
    proc = _ancestor_proc(
        tmp_path,
        [
            "sh",
            "-c",
            'python3 scripts/audit_legacy_references.py "$@"',
            "sh",
            "--path",
            NEEDLE,
        ],
    )

    assert audit.scan_processes(proc, NEEDLE) == []


def test_an_ancestor_executing_a_script_inside_the_tree_is_still_reported(tmp_path):
    """A supervisor running `/srv/old/supervisor.py` is an independent dependency."""
    proc = _ancestor_proc(tmp_path, ["python3", f"{NEEDLE}/supervisor.py"])

    hits = audit.scan_processes(proc, NEEDLE)

    assert len(hits) == 1, hits
    assert hits[0]["file"].endswith("/cmdline")


def test_python_check_hash_based_pycs_option_before_the_script(tmp_path):
    """`--check-hash-based-pycs always` takes a value; the following script is the dependency."""
    proc = _ancestor_proc(
        tmp_path,
        ["python3", "--check-hash-based-pycs", "always", f"{NEEDLE}/supervisor.py"],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_wrapper_option_before_the_audit_flags_is_reported(tmp_path):
    """`python3 -W "" /opt/gate.py --path /srv/old`: `-W` is a wrapper option, not an audit one."""
    proc = _ancestor_proc(
        tmp_path,
        ["python3", "-W", "", "/opt/gate.py", "--path", NEEDLE],
        cwd="/tmp",
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_empty_argument_still_reports_a_script_inside_the_tree(tmp_path):
    proc = _ancestor_proc(
        tmp_path,
        ["python3", "-W", "", f"{NEEDLE}/supervisor.py"],
        cwd="/tmp",
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_bash_shopt_option_before_the_script(tmp_path):
    """`bash -O extglob /srv/old/supervisor.sh`: `extglob` is an option value, not the script."""
    proc = _ancestor_proc(
        tmp_path, ["bash", "-O", "extglob", f"{NEEDLE}/supervisor.sh"]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_bash_plus_shopt_option_before_the_script(tmp_path):
    """`bash +O extglob /srv/old/supervisor.sh`: plus-prefixed shell options take a value too."""
    proc = _ancestor_proc(
        tmp_path, ["bash", "+O", "extglob", f"{NEEDLE}/supervisor.sh"]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_shell_clustered_c_flag_takes_the_next_arg_as_code(tmp_path):
    """`bash -ce 'exec /srv/old/bin/app'` runs the next argument as code."""
    proc = _ancestor_proc(tmp_path, ["bash", "-ce", f"exec {NEEDLE}/bin/app"])

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_shell_clustered_value_option_consumes_its_operand(tmp_path):
    """`bash -eo pipefail /srv/old/supervisor.sh` consumes `pipefail` for `-o`."""
    proc = _ancestor_proc(
        tmp_path, ["bash", "-eo", "pipefail", f"{NEEDLE}/supervisor.sh"]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_shell_clustered_value_option_wrapper_is_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["bash", "-eo", "pipefail", "/opt/gate.sh", "--path", NEEDLE]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_ancestor_executable_inside_the_tree_is_still_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path, [f"{NEEDLE}/bin/app", "--path", NEEDLE]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_wrapper_executable_inside_the_tree_is_still_reported(tmp_path):
    """`/srv/old/bin/timeout 600 sh /opt/gate.sh --path /srv/old` runs a wrapper from the tree."""
    proc = _ancestor_proc(
        tmp_path,
        [f"{NEEDLE}/bin/timeout", "600", "sh", "/opt/gate.sh", "--path", NEEDLE],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_relative_script_execution_inside_the_tree_is_still_reported(tmp_path):
    """`cd /srv && sh old-checkout/gate.sh` executes code inside the tree."""
    proc = _ancestor_proc(
        tmp_path, ["sh", "old-checkout/gate.sh", "--path", NEEDLE], cwd="/srv"
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_inline_code_executing_the_tree_is_still_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["bash", "-c", f"exec {NEEDLE}/bin/app"]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_attached_python_inline_code_is_still_reported(tmp_path):
    """Python accepts inline code glued to `-c`: `python3 -cexec(open('/srv/old/...'))`."""
    proc = _ancestor_proc(
        tmp_path,
        ["python3", f"-cexec(open('{NEEDLE}/supervisor.py').read())"],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_repeated_perl_inline_code_is_still_reported(tmp_path):
    """Perl accepts several `-e` options; the second one is not an argument to ignore."""
    proc = _ancestor_proc(
        tmp_path,
        ["perl", "-e", "1;", "-e", f"do '{NEEDLE}/supervisor.pl';"],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_attached_repeated_ruby_inline_code_is_still_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path,
        ["ruby", "-e'1;'", f"-e'load \"{NEEDLE}/supervisor.rb\"'"],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_argument_after_perl_inline_code_is_not_a_script(tmp_path):
    """`perl -e` forwarding the path to the named audit is exempt by the existing audit-name rule."""
    proc = _ancestor_proc(
        tmp_path,
        [
            "perl",
            "-e",
            'system("python3 scripts/audit_legacy_references.py", @ARGV)',
            "--",
            NEEDLE,
        ],
    )

    assert audit.scan_processes(proc, NEEDLE) == []


def test_attached_php_script_flag_is_still_reported(tmp_path):
    """PHP accepts the script filename glued to `-f`: `php -f/srv/old/supervisor.php`."""
    proc = _ancestor_proc(
        tmp_path, ["php", f"-f{NEEDLE}/supervisor.php"]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_repeated_php_inline_code_phases_are_still_reported(tmp_path):
    """PHP runs `-B`, `-R` and `-E` phase code together; a later phase is still executed."""
    proc = _ancestor_proc(
        tmp_path,
        [
            "php",
            "-B",
            'passthru("/opt/gate.sh");',
            "-R",
            f'require "{NEEDLE}/worker.php";',
        ],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_php_configuration_option_after_the_script_is_still_reported(tmp_path):
    """`php -f /opt/gate.php -c /srv/old/php.ini` still consumes the configuration in the tree."""
    proc = _ancestor_proc(
        tmp_path,
        ["php", "-f", "/opt/gate.php", "-c", f"{NEEDLE}/php.ini"],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_php_attached_script_with_configuration_option_is_still_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path,
        ["php", "-f/opt/gate.php", "-c", f"{NEEDLE}/php.ini"],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_php_positional_argument_after_the_script_is_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["php", "-f", "/opt/gate.php", NEEDLE]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_unrecognized_launcher_argument_is_still_reported(tmp_path):
    """`java -jar /srv/old/supervisor.jar` is an independent dependency, not a forwarding wrapper."""
    proc = _ancestor_proc(
        tmp_path, ["java", "-jar", f"{NEEDLE}/supervisor.jar"]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_unknown_interpreter_option_is_conservatively_reported(tmp_path):
    """An option the parser cannot classify must not hide the script after it."""
    proc = _ancestor_proc(
        tmp_path,
        ["python3", "--future-option", "always", f"{NEEDLE}/supervisor.py"],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_unknown_wrapper_option_is_conservatively_reported(tmp_path):
    """A wrapper option outside the table may consume the path; fail safe rather than exempt."""
    proc = _ancestor_proc(
        tmp_path,
        ["sudo", "--future-option", "root", "sh", "/opt/gate.sh", "--path", NEEDLE],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_an_unknown_attached_option_value_is_conservatively_reported(tmp_path):
    """An unknown attached option carrying a path is caught by the candidate scan."""
    proc = _ancestor_proc(tmp_path, ["php", f"-X{NEEDLE}/ext.php"])

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_node_options_after_inline_code_are_still_reported(tmp_path):
    """Node accepts `--require` after `-e`; the preload in the tree is a live dependency."""
    proc = _ancestor_proc(
        tmp_path,
        [
            "node",
            "-e",
            'require("child_process").spawnSync("/opt/gate.sh")',
            "--require",
            f"{NEEDLE}/preload.js",
        ],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_node_attached_openssl_config_option_is_still_reported(tmp_path):
    """`--openssl-config=/srv/old/openssl.cnf` consumes configuration inside the tree."""
    proc = _ancestor_proc(
        tmp_path,
        [
            "node",
            f"--openssl-config={NEEDLE}/openssl.cnf",
            "-e",
            'require("child_process").spawnSync("/opt/gate.sh")',
        ],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_node_inline_wrapper_with_a_forwarded_path_argument_is_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path,
        [
            "node",
            "-e",
            'require("child_process").spawnSync("/opt/gate.sh", process.argv.slice(1))',
            "--",
            NEEDLE,
        ],
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_stdin_shell_wrapper_argument_is_reported(tmp_path):
    """`bash -s -- /srv/old`: `-s` is a shell option, so the rule reports fail-safe."""
    proc = _ancestor_proc(tmp_path, ["bash", "-s", "--", NEEDLE])

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_shell_script_after_double_dash_is_still_reported(tmp_path):
    proc = _ancestor_proc(tmp_path, ["bash", "--", f"{NEEDLE}/gate.sh"])

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_script_execution_inside_the_tree_behind_timeout_is_still_reported(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["timeout", "600", "python3", f"{NEEDLE}/supervisor.py"]
    )

    assert len(audit.scan_processes(proc, NEEDLE)) == 1


def test_a_wrapper_whose_cwd_is_inside_the_tree_is_still_reported(tmp_path):
    """The command-line exemption must never hide the separate cwd dependency."""
    old_tree = tmp_path / "old-checkout"
    old_tree.mkdir()
    proc = _ancestor_proc(
        tmp_path, ["sh", "/opt/gate.sh", "--path", str(old_tree)], cwd=old_tree
    )

    hits = audit.scan_processes(proc, str(old_tree))

    assert any(hit["file"].endswith("/cwd") for hit in hits), hits


def test_an_unrelated_wrapper_process_is_still_reported(tmp_path):
    """Only the invocation chain is exempt; the same walk started elsewhere is a reference."""
    proc = _proc_entry(tmp_path, 4242, ["sh", "/opt/gate.sh", "--path", NEEDLE])

    hits = audit.scan_processes(proc, NEEDLE)

    assert len(hits) == 1, hits


def test_a_sibling_prefix_in_a_wrapper_argument_is_not_a_reference(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["sh", "/opt/gate.sh", "--path", f"{NEEDLE}-loop"]
    )

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_sibling_script_path_is_not_a_reference(tmp_path):
    """`sh /srv/old-checkout-loop/supervisor.sh` names the sibling tree, not the audited one."""
    proc = _ancestor_proc(tmp_path, ["sh", f"{NEEDLE}-loop/supervisor.sh"])

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_sibling_attached_option_value_is_not_a_reference(tmp_path):
    proc = _ancestor_proc(tmp_path, ["php", f"-f{NEEDLE}-loop/supervisor.php"])

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_sibling_relative_script_path_is_not_a_reference(tmp_path):
    proc = _ancestor_proc(
        tmp_path, ["sh", "old-checkout-loop/gate.sh"], cwd="/srv"
    )

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_wrapper_forwarding_multiple_audit_path_options_is_not_reported(tmp_path):
    """Every needle occurrence is an audit path-option value; audit flags stay recognized."""
    proc = _ancestor_proc(
        tmp_path,
        [
            "sh",
            "/opt/gate.sh",
            "--path",
            NEEDLE,
            "--cron-dir",
            f"{NEEDLE}/cron",
            "--json",
        ],
    )

    assert audit.scan_processes(proc, NEEDLE) == []
