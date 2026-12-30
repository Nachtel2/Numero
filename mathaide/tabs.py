"""Several graphs open at once, and keeping them in a file: what the tabs and the File menu do."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from mathaide import saving, style
from mathaide.ink import Ink
from mathaide.marks import Marks
from mathaide.panels import Bar, Box, Strip
from mathaide.request import RequestError
from mathaide.saving import SaveError

log = logging.getLogger(__name__)
MOST = 16
NTH = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
NUMBERS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split(), 1)}
WHICH = rf"(?:(?P<way>next|previous|last|other)|(?P<nth>{'|'.join(NTH)}|\d+(?:st|nd|rd|th)))"
NUMBER = rf"(?P<number>\d+|{'|'.join(NUMBERS)})"
WORK = r"(?:(?:this|it|that|everything|all(?: of (?:this|it))?|my work|the (?:file|lesson|session|tabs?|work|state|drawings?)|these tabs|(?:the )?current state|(?:this|my) (?:file|lesson|session|state))\s*)"


class Blank:
    """What marks are kept on before there is a visual."""

    def __init__(self):
        self.ink, self.past = Ink(), []


@dataclass
class Tab:
    """What each tab has of its own. The stage holds the open one's; these are the rest, put away."""
    visual: object = None
    earlier: list = field(default_factory=list)  # visuals shown before, for "undo"
    example: int = 0
    chosen: bool = False
    blank: Blank = field(default_factory=Blank)
    name: str | None = None  # given by hand

    @property
    def title(self) -> str:
        return self.name or (self.visual.title if self.visual else "New tab")

    @property
    def used(self) -> bool:
        return self.visual is not None or bool(self.blank.ink.lines)


HELD = ("visual", "earlier", "example", "chosen", "blank")


def read_tabs(request: str) -> tuple | None:
    """("new" | "close" | "go" | "rename" | "reopen" | "file" ..., detail) for a request about tabs or files."""
    raw = re.sub(r"\s+", " ", request).strip(" .,!?")
    raw = re.sub(r"^(?:(?:please|now|okay|ok|can you|could you|numero,?) )+|,? please$", "", raw, flags=re.I)
    s = raw.lower()
    if re.fullmatch(r"(?:(?:open|add|make|create|start|give me|get|show me) )?(?:up )?(?:a |an )?(?:new|another|empty|blank)(?: (?:empty|blank))? tab", s) or s in ("add a tab", "add tab", "open a tab"):
        return "new", None
    if m := re.fullmatch(r"(.+?),? in (?:a|an|another) (?:new |separate |different |other )?tab", raw, re.I):
        return "new", re.sub(r"^open (?=an? |the )", "show me ", m[1], flags=re.I)
    if re.fullmatch(r"(?:re-?open|bring back|restore|undo closing)(?: (?:the|that|a|my))?(?: last)?(?: closed?)? tab(?: i closed)?", s):
        return "reopen", None
    tab = rf"(?:(?:the |this |that |my |current )*(?:(?:{WHICH} |current )?tab(?: (?:number )?{NUMBER})?))"
    if m := re.fullmatch(rf"(?:close|remove|delete|get rid of|shut) {tab}", s):
        return "close", which(m)
    if (m := re.fullmatch(rf"(?:(?:go|switch|move|change|jump|flip)(?: back| over)? to|show(?: me)?|open|select|back to)? ?{tab}", s)) and which(m) is not None:
        return "go", which(m)
    if m := re.fullmatch(r"(?:rename|name|call|title|label) (?:the |this |current )*tab(?: (?:to|as|it))? (.+)|(?:rename|name) (?:the |this |current )*tab()", raw, re.I):
        return "rename", (m[1] or "").strip("\"'“”")
    if re.fullmatch(r"(?:(?:start|make|open|create) )?(?:a )?(?:new|fresh) (?:file|lesson|session|document|project)|file new", s):
        return "file new", None
    if m := re.fullmatch(rf"save {WORK}?\s*(?:as|under(?: the name)?|with the name|called|named) ?(.*)", raw, re.I):
        return "save as", re.sub(r"^(?:a |the )?(?:new )?file (?:called |named )?", "", m[1]).strip("\"'“”")
    if re.fullmatch(rf"save(?: {WORK.replace(chr(92) + 's*', '')})?(?: now)?|save (?:a |the )?file", s):
        return "save", None
    if re.fullmatch(rf"(?:open|load|restore|bring back)(?: up)? (?:the |my )?{saving.LAST.lower()}", s):
        return "open named", saving.LAST
    if re.fullmatch(r"(?:open|load|show(?: me)?|browse|find)(?: up)?(?: (?:a|the|my|an|all|all my))?(?: (?:previous|old|older|earlier|existing|saved|recent|last))? (?:files?|saves?|lessons?|sessions?|work)|(?:open|load) something(?: i saved)?|open", s) and s != "show work":
        return "open", None
    if m := re.fullmatch(r"(?:open|load|bring up|go back to)(?: up)? (?:the |my )?(?:(?:file|lesson|save|saved file|session)(?: called| named)? )?(.+)", raw, re.I):
        return "open named", m[1].strip("\"'“”")
    if s in ("quit", "exit", "quit numero", "exit numero", "close numero", "close the program", "quit the program", "close the window"):
        return "quit", None
    if s in ("cancel", "never mind", "nevermind", "forget it", "don't"):
        return "cancel", None
    return None


def which(m) -> int | str | None:
    """The tab meant: a place from 0, "next", "previous" or "last"."""
    if m["way"]:
        return "next" if m["way"] == "other" else m["way"]
    if m["nth"]:
        return NTH.get(m["nth"], int(re.sub(r"\D", "", m["nth"]) or 1) - 1)
    return NUMBERS.get(m["number"], 0) - 1 if m["number"] in NUMBERS else int(m["number"]) - 1 if m["number"] else None


class Tabs:
    """The part of the stage that looks after tabs and files."""
    folder: Path | None = None  # where saves go

    def setup_tabs(self):
        self.tabs, self.current, self.closed = [Tab()], 0, []
        self.file: Path | None = None
        self.changes = self.saved_changes = 0
        self.bar, self.strip, self.box = Bar(), Strip(), Box()
        if self.window:
            self.add(*self.bar.mobjects, *self.strip.mobjects)
        self.draw_tabs()

    @property
    def saves_folder(self) -> Path:
        return self.folder or saving.default_folder()

    def touch(self):
        """Something worth saving changed."""
        self.changes += 1

    @property
    def unsaved(self) -> bool:
        self.put_away()
        return self.changes != self.saved_changes and any(tab.used for tab in self.tabs)

    def draw_tabs(self):
        self.put_away()
        self.strip.draw([tab.title for tab in self.tabs], self.current)
        name = (self.file.stem if self.file else "") + ("" if self.changes == self.saved_changes or not self.file else "  (changed)")
        if name != self.bar.file:
            self.bar.file = name
            self.bar.draw()

    # -- Tabs --

    def put_away(self):
        for name in HELD:
            setattr(self.tabs[self.current], name, getattr(self, name))

    def take_out(self, i: int):
        """Show tab i, whatever was showing before."""
        if self.visual:
            self.remove(*self.visual.mobjects)
        self.remove(*self.overlay)
        self.overlay, self.dragging, self.rubbed = [], None, None
        self.current = i
        for name in HELD:
            setattr(self, name, getattr(self.tabs[i], name))
        if self.visual:
            self.visual.hover, self.visual.dirty = None, True
            self.put_on_scene(self.visual)
        else:
            self.frame.to_default_state()
        self.sync()
        self.message = ""

    def finish_marking(self):
        self.board.ink.finish()
        self.rubbed = self.dragging = None

    def new_tab(self):
        if len(self.tabs) >= MOST:
            raise RequestError(f"There's room for {MOST} tabs. Close one first.")
        self.finish_marking()
        self.put_away()
        self.tabs.append(Tab())
        self.take_out(len(self.tabs) - 1)
        self.touch()

    def go_to(self, place: int | str):
        count = len(self.tabs)
        i = {"next": (self.current + 1) % count, "previous": (self.current - 1) % count, "last": count - 1}.get(place, place)
        if not 0 <= i < count:
            raise RequestError(f"There {'is only 1 tab' if count == 1 else f'are only {count} tabs'}.")
        self.finish_marking()
        self.put_away()
        if i != self.current:
            self.take_out(i)

    def close_tab(self, place: int | str | None = None):
        count = len(self.tabs)
        i = {None: self.current, "next": (self.current + 1) % count, "previous": (self.current - 1) % count, "last": count - 1}.get(place, place)
        if not 0 <= i < count:
            raise RequestError(f"There {'is only 1 tab' if count == 1 else f'are only {count} tabs'}.")
        self.finish_marking()
        self.put_away()
        if self.tabs[i].used:
            self.closed = [*self.closed[-9:], (i, self.tabs[i])]
        elif count == 1:
            return
        now = self.tabs[self.current]
        self.tabs = [tab for k, tab in enumerate(self.tabs) if k != i] or [Tab()]
        if now in self.tabs:
            self.current = self.tabs.index(now)
        else:
            self.take_out(min(i, len(self.tabs) - 1))
        self.touch()

    def reopen_tab(self):
        if not self.closed:
            raise RequestError("There's no closed tab to bring back.")
        i, tab = self.closed.pop()
        self.finish_marking()
        self.put_away()
        if len(self.tabs) == 1 and not self.tabs[0].used:
            self.tabs = [tab]
        else:
            self.tabs.insert(min(i, len(self.tabs)), tab)
        self.take_out(self.tabs.index(tab))
        self.touch()

    def rename_tab(self, name: str):
        name = name.strip()[:40]
        self.tabs[self.current].name = name or None
        self.touch()

    # -- Files --

    def packed(self) -> dict:
        self.finish_marking()
        self.put_away()
        return {"current": self.current, "tabs": [
            {"name": tab.name, "example": tab.example, "chosen": tab.chosen, "ink": saving.encode_ink(tab.blank.ink), "visual": saving.encode_visual(tab.visual) if tab.visual else None} for tab in self.tabs]}

    def unpacked(self, made: dict) -> tuple[list[Tab], int]:
        """All the tabs in a save, before any of them replaces what's here."""
        try:
            tabs = []
            for one in made["tabs"][:MOST]:
                tab = Tab(example=int(one["example"]), chosen=bool(one["chosen"]), name=str(one["name"])[:40] if one["name"] else None)
                saving.decode_ink(tab.blank.ink, one["ink"])
                if one["visual"]:
                    tab.visual = saving.decode_visual(one["visual"], self.prepare)
                tabs.append(tab)
            return tabs or [Tab()], min(max(int(made["current"]), 0), max(len(tabs) - 1, 0))
        except Exception as error:
            log.warning("Couldn't read a save", exc_info=True)
            raise SaveError("That file is damaged, so I left everything as it was.") from error

    def save_to(self, path: Path):
        try:
            saving.write(path, self.packed())
        except SaveError as error:
            raise RequestError(str(error)) from error
        self.file, self.saved_changes = path, self.changes

    def save_as(self, name: str, sure=False):
        """Save under a name, checking first if there's another save called that."""
        try:
            path = self.saves_folder / (saving.tidy_name(name) + saving.ENDING)
        except SaveError as error:
            raise RequestError(str(error)) from error
        there = saving.find_save(self.saves_folder, path.stem)
        path = there or path
        if there and there != self.file and not sure:
            if not self.window:
                raise RequestError(f"There's already a save called “{path.stem}”.")
            self.ask(f"Replace “{path.stem}”?", [("Replace", lambda _: self.save_as(name, sure=True)), ("Cancel", None)], "There's already a save with that name.")
            return
        self.save_to(path)

    def open_file(self, path: Path):
        try:
            tabs, current = self.unpacked(saving.read(path))
        except SaveError as error:
            raise RequestError(str(error)) from error
        self.replace_all(tabs, current)
        self.file, self.saved_changes = path, self.changes

    def replace_all(self, tabs: list[Tab], current: int):
        self.finish_marking()
        self.tabs[self.current] = Tab()  # its pieces leave the scene in take_out
        self.tabs, self.closed = tabs, []
        self.take_out(current)
        self.file = None
        self.touch()
        self.saved_changes = self.changes

    def tear_down(self):
        if self.window:
            self.keep_last()
        super().tear_down()

    def keep_last(self):
        """On the way out, keep anything unsaved as "Last session"."""
        try:
            if self.unsaved:
                saving.write(self.saves_folder / (saving.LAST + saving.ENDING), self.packed())
        except Exception:
            log.exception("Couldn't keep what was open")

    # -- Asking --

    def ask(self, *about, **more):
        if not self.box.open:
            self.add(*self.box.mobjects)
        self.box.ask(*about, **more)

    def dismiss(self):
        if self.box.open:
            self.box.close()
            self.remove(*self.box.mobjects)

    def answer(self, run):
        """Carry out a button or row of the box. What goes wrong is said there, so it can be put right."""
        typed = self.box.typed
        self.dismiss()
        if run is None:
            return
        asked = self.box.heading, self.box.buttons, self.box.note, typed, self.box.rows
        try:
            run(typed)
        except RequestError as problem:
            if typed is None and not asked[4]:
                self.message = str(problem)
                self.draw_prompt()
                return
            self.ask(*asked[:3], typed=typed, rows=asked[4])
            self.box.fresh = False
            self.box.complain(str(problem))

    def unless_unsaved(self, then):
        """Do something that replaces everything, asking first if that would lose work."""
        if not self.unsaved or not self.window:
            then()
            return

        def save_first(_):
            if self.file:
                self.save_to(self.file)
                then()
            else:
                self.ask_name(then)
        self.ask("Save what's open first?", [("Save", save_first), ("Don't save", lambda _: then()), ("Cancel", None)], "Otherwise it will be lost.")

    def ask_name(self, then=None):
        def run(name):
            self.save_as(name)
            if then and not self.box.open:
                then()
        self.ask("Save as", [("Save", run), ("Cancel", None)], f"in {self.saves_folder}".replace("$", ""), typed=self.file.stem if self.file else self.suggestion())

    def suggestion(self) -> str:
        self.put_away()
        title = next((tab.title for tab in self.tabs if tab.used), "Lesson")
        return re.sub(r"[^\w' -]", "", title).strip() or "Lesson"

    def ask_open(self):
        found = saving.saves(self.saves_folder)

        def when(path):
            at = datetime.fromtimestamp(path.stat().st_mtime)
            return f"{at.day} {at:%b %Y, %H:%M}"
        if not found:
            self.ask("Nothing saved yet", [("OK", None)], f"Saves are kept in {self.saves_folder}".replace("$", ""))
            return
        self.ask("Open", [("Cancel", None)], f"in {self.saves_folder}".replace("$", ""), rows=[(p.stem, when(p), lambda _, p=p: self.unless_unsaved(lambda: self.open_file(p))) for p in found])

    # -- Requests --

    @staticmethod
    def words_of(said: str) -> str:
        return re.sub(r"[^a-z0-9 ]", "", said.lower()).strip()

    def handle_tabs(self, request: str) -> bool:
        """Carry out a request about tabs or files; False if it's about something else."""
        if self.box.open and (chosen := next((run for name, run in self.box.buttons if self.words_of(name) == self.words_of(request)), self)) is not self:
            self.answer(chosen)  # said rather than clicked
            return True
        found = read_tabs(request)
        if found is None:
            return False
        what, detail = found
        if what != "cancel":
            self.dismiss()
        if what == "open named":
            path = saving.find_save(self.saves_folder, detail)
            if path is None:
                if re.match(r"\W*(?:open|load)(?: up)? (?:the |my )?(?:file|lesson|save|saved file|session)\b", request.lower()):
                    raise RequestError(f"There's no save called “{detail}”. Say: open a file")
                return False
            self.unless_unsaved(lambda: self.open_file(path))
        elif what == "cancel":
            if not self.box.open:
                return False
            self.dismiss()
        elif what == "new":
            self.new_tab()
            if detail:
                self.apply(detail)
        elif what == "close":
            self.close_tab(detail)
        elif what == "go":
            self.go_to(detail)
        elif what == "reopen":
            self.reopen_tab()
        elif what == "rename":
            if detail:
                self.rename_tab(detail)
            else:
                self.ask("Name this tab", [("OK", self.rename_tab), ("Cancel", None)], typed=self.tabs[self.current].title)
        elif what == "file new":
            self.unless_unsaved(lambda: self.replace_all([Tab()], 0))
        elif what == "save" and self.file:
            self.save_to(self.file)
        elif what == "save" or what == "save as" and not detail:
            if not self.window:
                raise RequestError("Say what to call it. Try: save as lesson 1")
            self.ask_name()
        elif what == "save as":
            self.save_as(detail)
        elif what == "open":
            self.ask_open()
        elif what == "quit":
            self.quit_interaction = True
        self.report(request, [what])
        return True

    # -- Mouse --

    def press_panels(self, point) -> bool:
        """A click on anything around the graph; False if it was on none of it."""
        if self.box.open:
            if not (self.box.box[0] <= point[0] <= self.box.box[1] and self.box.box[2] <= point[1] <= self.box.box[3]):
                return True  # it has to be answered
            self.box.follow(point)
            run = next(((one, run) for one, run in enumerate(r for _, r in self.box.places) if self.box.over == one), None)
            if run:
                self.answer(run[1])
            return True
        if self.bar.open or self.bar.covers(point):
            was, request = self.bar.open, self.bar.press(point)
            if request:
                self.bar.show(None)
                self.submit(request)
            elif was and self.bar.open == was:
                self.bar.show(None)  # clicked elsewhere
            if self.bar.open:
                self.show_menu(False)
            return was is not None or self.bar.open is not None
        hit = self.strip.hit(point)
        if hit is None or self.menu.open:
            return False
        if hit == "+":
            self.submit("new tab")
        else:
            self.submit(f"{'close' if hit[0] == 'close' else 'go to'} tab {hit[1] + 1}")
        return True

    def follow_panels(self, point) -> bool:
        """The mouse moved; True if it's over something that covers the graph."""
        if self.box.open:
            self.box.follow(point)
            return True
        self.bar.follow(point)
        self.strip.follow(point)
        return self.bar.covers(point)
