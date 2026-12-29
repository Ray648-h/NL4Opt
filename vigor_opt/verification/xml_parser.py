from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

ALLOWED_TAGS = {"DECLARATION", "OBJ_DIR", "OBJ_NAME", "CONST_DIR", "CONST_TYPE",
                "OPERATOR", "LIMIT", "VAR", "PARAM"}


class CandidateXMLParseError(ValueError):
    pass


def parse_candidate_xml(raw_xml: str) -> Dict[str, Any]:
    if re.search(r"<!DOCTYPE|<!ENTITY", raw_xml, flags=re.IGNORECASE):
        raise CandidateXMLParseError("DTD and entities are forbidden")
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        raise CandidateXMLParseError(f"XML parse failure: {exc}") from exc
    declarations = [root] if root.tag == "DECLARATION" else list(root.iter("DECLARATION"))
    if len(declarations) != 1:
        raise CandidateXMLParseError(f"expected exactly one DECLARATION, found {len(declarations)}")
    declaration = declarations[0]
    unknown = {element.tag for element in declaration.iter()} - ALLOWED_TAGS
    if unknown:
        raise CandidateXMLParseError(f"unsupported tags: {sorted(unknown)}")
    ordered: List[Dict[str, str]] = []
    fields: Dict[str, List[str]] = {tag: [] for tag in ALLOWED_TAGS if tag != "DECLARATION"}
    for element in declaration.iter():
        if element is declaration:
            continue
        text = " ".join("".join(element.itertext()).split())
        # Only leaf elements are semantic fields; wrappers are not accepted above.
        if len(element) == 0:
            fields[element.tag].append(text)
            ordered.append({"tag": element.tag, "text": text})
    return {"fields": fields, "ordered_fields": ordered, "raw_tag": declaration.tag}
