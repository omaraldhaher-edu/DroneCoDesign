"""Attach native, click-to-play H.264 media to the four comparison posters."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/comparison_presentation"
OUT = ROOT / "presentation"
VIDEOS = {13: "gate_race", 14: "payload_delivery", 15: "dark_shaft", 16: "dark_branch"}
ORDER = (1, 2, 3, 13, 4, 5, 14, 6, 15, 8, 7, 9, 10, 11, 16, 12)
NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pkg": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
    "p14": "http://schemas.microsoft.com/office/powerpoint/2010/main",
}
REL_TYPES = (NS["r"] + "/video", "http://schemas.microsoft.com/office/2007/relationships/media")


def q(name):
    namespace, local = name.split(":")
    return f"{{{NS[namespace]}}}{local}"


def add(parent, name, **attrs):
    return etree.SubElement(parent, q(name), **attrs)


def update_poster(slide, relationships, name):
    pictures = slide.findall(".//" + q("p:pic"))
    if len(pictures) != 1 or slide.find(q("p:timing")) is not None:
        raise ValueError("A comparison slide must have one poster and no existing timing.")
    rel_ids = {node.get("Id") for node in relationships}
    next_id = 1
    ids = []
    for rel_type in REL_TYPES:
        while f"rId{next_id}" in rel_ids:
            next_id += 1
        rel_id = f"rId{next_id}"
        ids.append(rel_id)
        rel_ids.add(rel_id)
        add(relationships, "pkg:Relationship", Id=rel_id, Type=rel_type, Target=f"../media/{name}.mp4")

    picture = pictures[0].find(q("p:nvPicPr"))
    props = picture.find(q("p:cNvPr"))
    props.set("name", name.replace("_", " ").capitalize() + " video")
    add(props, "a:hlinkClick", action="ppaction://media")
    media_props = picture.find(q("p:nvPr"))
    add(media_props, "a:videoFile", **{q("r:link"): ids[0]})
    ext = add(add(media_props, "p:extLst"), "p:ext", uri="{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}")
    etree.SubElement(ext, q("p14:media"), {q("r:embed"): ids[1]}, nsmap={"p14": NS["p14"]})

    timing = etree.Element(q("p:timing"))
    extensions = slide.find(q("p:extLst"))
    if extensions is None:
        slide.append(timing)
    else:
        extensions.addprevious(timing)
    root = add(add(add(timing, "p:tnLst"), "p:par"), "p:cTn",
               id="1", dur="indefinite", restart="never", nodeType="tmRoot")
    media = add(add(add(root, "p:childTnLst"), "p:video"), "p:cMediaNode", vol="80000")
    trigger = add(media, "p:cTn", id="2", fill="hold", display="0")
    add(add(trigger, "p:stCondLst"), "p:cond", delay="indefinite")
    add(add(media, "p:tgtEl"), "p:spTgt", spid=props.get("id"))


def slide_paths(number):
    return f"ppt/slides/slide{number}.xml", f"ppt/slides/_rels/slide{number}.xml.rels"


def read_xml(archive, name):
    return etree.fromstring(archive.read(name))


def get_slide_order(archive):
    rels = read_xml(archive, "ppt/_rels/presentation.xml.rels")
    target = {rel.get("Id"): rel.get("Target") for rel in rels}
    slides = read_xml(archive, "ppt/presentation.xml").find(q("p:sldIdLst"))
    return [Path(target[slide.get(q("r:id"))]).name for slide in slides]


def verify(path):
    with ZipFile(path) as deck:
        if deck.testzip() is not None:
            raise ValueError("The presentation archive is corrupt.")
        if get_slide_order(deck) != [f"slide{i}.xml" for i in ORDER]:
            raise ValueError("Slide order differs from the run of show.")
        types = read_xml(deck, "[Content_Types].xml")
        assert any(t.get("Extension") == "mp4" and t.get("ContentType") == "video/mp4" for t in types)
        for number, name in VIDEOS.items():
            slide_path, rel_path = slide_paths(number)
            slide, rels = read_xml(deck, slide_path), read_xml(deck, rel_path)
            paths = {rel.get("Id"): (rel.get("Target"), rel.get("Type")) for rel in rels}
            properties = slide.find(".//" + q("p:pic")).find(q("p:nvPicPr"))
            video_id = properties.find(".//" + q("a:videoFile")).get(q("r:link"))
            media_id = properties.find(".//" + q("p14:media")).get(q("r:embed"))
            assert paths[video_id] == (f"../media/{name}.mp4", REL_TYPES[0])
            assert paths[media_id] == (f"../media/{name}.mp4", REL_TYPES[1])
            assert slide.find(".//" + q("p:spTgt")).get("spid") == properties.find(q("p:cNvPr")).get("id")
            embedded = deck.read(f"ppt/media/{name}.mp4")
            assert sha256(embedded).digest() == sha256((OUT / "clips" / f"{name}.mp4").read_bytes()).digest()
        print("Verified 16 ordered slides, 4 playback targets and exact embedded MP4 hashes.")


def main():
    final = OUT / "Task2Drone Final Presentation.pptx"
    replacement = {}
    with ZipFile(BUILD / "staging" / "Editable.pptx") as source:
        expected = [f"slide{i}.xml" for i in range(1, 17)]
        if get_slide_order(source) != expected:
            raise ValueError("The editable deck has an unexpected source order.")
        types = read_xml(source, "[Content_Types].xml")
        add(types, "ct:Default", Extension="mp4", ContentType="video/mp4")
        replacement["[Content_Types].xml"] = types
        presentation = read_xml(source, "ppt/presentation.xml")
        slide_list = presentation.find(q("p:sldIdLst"))
        original = list(slide_list)
        for slide in original:
            slide_list.remove(slide)
        slide_list.extend(original[index - 1] for index in ORDER)
        replacement["ppt/presentation.xml"] = presentation

        for number, name in VIDEOS.items():
            slide_path, rel_path = slide_paths(number)
            slide, rels = read_xml(source, slide_path), read_xml(source, rel_path)
            update_poster(slide, rels, name)
            replacement.update({slide_path: slide, rel_path: rels})

        with ZipFile(final, "w", compression=ZIP_DEFLATED) as output:
            for entry in source.namelist():
                data = etree.tostring(replacement[entry], encoding="UTF-8", xml_declaration=True) if entry in replacement else source.read(entry)
                output.writestr(entry, data)
            for name in VIDEOS.values():
                output.write(OUT / "clips" / f"{name}.mp4", f"ppt/media/{name}.mp4")
    verify(final)


if __name__ == "__main__":
    main()
