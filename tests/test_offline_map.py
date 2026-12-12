"""Offline acquisition tests; real PBF fixture requires optional pyosmium."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from src.hanoi_route_art.offline_map import (
    padded_bounds, extract_path, collect_local_nodes, write_local_ways, extract_highways,
)


class OfflineTests(unittest.TestCase):
    def test_bbox(self):
        self.assertEqual(padded_bounds((105.,20.,106.,21.),0.25),(104.75,19.75,106.25,21.25))
        with self.assertRaises(ValueError):
            padded_bounds((106.,20.,105.,21.))

    def test_node_and_way_selection(self):
        def node(i,x,y,valid=True):
            return SimpleNamespace(id=i,lon=x,lat=y,location=SimpleNamespace(valid=lambda:valid))
        local = collect_local_nodes([node(1,105.5,20.5),node(2,107.,20.5),
                                    node(3,105.5,20.5,False)],(105.,20.,106.,21.),0)
        self.assertEqual(local,{1})
        def way(i,refs,tags):
            return SimpleNamespace(id=i,tags=tags,nodes=[SimpleNamespace(ref=n) for n in refs])
        retained = []
        writer = SimpleNamespace(add_way=lambda w:retained.append(w.id))
        selected = write_local_ways([
            way(10,[1,2],{"highway":"residential"}),
            way(11,[2],{"highway":"residential"}),
            way(12,[1],{"building":"yes"}),
        ],local,writer,0)
        self.assertEqual(selected,1)
        self.assertEqual(retained,[10])

    def test_extract_cache_identity(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"source.osm.pbf"
            p.write_bytes(b"old")
            a = extract_path(p,(0,0,1,1),d,"test")
            self.assertEqual(a,extract_path(p,(0,0,1,1),d,"test"))
            self.assertNotEqual(a,extract_path(p,(0,0,2,2),d,"test"))
            p.write_bytes(b"longer")
            self.assertNotEqual(a,extract_path(p,(0,0,1,1),d,"test"))

    @unittest.skipUnless(importlib.util.find_spec("osmium"),"optional osmium not installed")
    def test_reference_complete_pbf(self):
        import osmium
        with TemporaryDirectory() as d:
            root = Path(d)
            source = root/"source.osm.pbf"
            with osmium.SimpleWriter(str(source)) as writer:
                writer.add_node(osmium.osm.mutable.Node(id=1,location=(105.5,20.5)))
                writer.add_node(osmium.osm.mutable.Node(id=2,location=(107.,20.5)))
                writer.add_node(osmium.osm.mutable.Node(id=3,location=(107.,20.6)))
                writer.add_way(osmium.osm.mutable.Way(id=10,nodes=[1,2],tags={"highway":"residential"}))
                writer.add_way(osmium.osm.mutable.Way(id=11,nodes=[2,3],tags={"highway":"residential"}))
            result = extract_highways(source,(105.,20.,106.,21.),root,"test")
            self.assertEqual({n.id for n in osmium.FileProcessor(str(result),osmium.osm.NODE)},{1,2})
            self.assertEqual({w.id for w in osmium.FileProcessor(str(result),osmium.osm.WAY)},{10})
            self.assertEqual(result,extract_highways(source,(105.,20.,106.,21.),root,"test"))


if __name__ == "__main__":
    unittest.main()
