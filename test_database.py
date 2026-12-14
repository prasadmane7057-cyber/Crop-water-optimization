import atexit
import importlib.util
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

test_database_dir = tempfile.TemporaryDirectory()
atexit.register(test_database_dir.cleanup)
original_env = {
    name: os.environ.get(name)
    for name in ('DATABASE_URL', 'IRRIGATION_DB_FILE', 'VERCEL')
}
os.environ.pop('DATABASE_URL', None)
os.environ.pop('VERCEL', None)
os.environ['IRRIGATION_DB_FILE'] = os.path.join(
    test_database_dir.name,
    'test.sqlite3'
)
try:
    spec = importlib.util.spec_from_file_location(
        'database_under_test',
        os.path.join(os.path.dirname(__file__), 'database.py')
    )
    database = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = database
    spec.loader.exec_module(database)
finally:
    sys.modules.pop('database_under_test', None)
    for name, value in original_env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        database.init_db()
        conn = database.get_db_connection()
        try:
            for table in (
                'field_feedback',
                'sensor_telemetry',
                'prediction_logs',
                'users'
            ):
                database.execute(conn, f'DELETE FROM {table}')
            conn.commit()
        finally:
            conn.close()

    def test_prediction_logging_and_statistics(self):
        prediction_id = database.log_prediction({
            'decision': 'Yes',
            'recommended_liters': 8.0,
            'liters_saved': 2.0,
            'explanation': ['low soil moisture']
        })

        records = database.get_recent_predictions(crop='Wheat', decision='Yes')
        stats = database.get_system_statistics()

        self.assertEqual(records[0]['id'], prediction_id)
        self.assertEqual(records[0]['reasons'], ['low soil moisture'])
        self.assertEqual(stats['total_predictions'], 1)
        self.assertEqual(stats['total_irrigate_recommendations'], 1)
        self.assertEqual(stats['overall_water_saving_pct'], 20.0)

    def test_sensor_logging_and_field_feedback(self):
        prediction_id = database.log_prediction({'decision': 'No'})
        sensor_id = database.log_sensor_ingest(
            'sensor-1', 'Tomato', 18.0, 27.0, 0.0,
            actuate=True, liters=120.0, duration_sec=300,
            status='ACCEPTED', reasons=[]
        )
        feedback_id = database.add_field_feedback(
            prediction_id, 120.0, 23.0, 'healthy', 'test record'
        )

        self.assertGreater(sensor_id, 0)
        self.assertGreater(feedback_id, 0)
        self.assertEqual(database.get_system_statistics()['total_sensor_ingests'], 1)

    def test_postgres_insert_uses_returning_id(self):
        class FakeCursor:
            def fetchone(self):
                return {'id': 42}

        class FakeConnection:
            def execute(self, query, params):
                self.query = query
                self.params = params
                return FakeCursor()

        conn = FakeConnection()
        with patch.object(database, 'USE_POSTGRES', True):
            record_id = database._insert_id(
                conn,
                'INSERT INTO users (email) VALUES (?)',
                ('farmer@example.com',)
            )

        self.assertEqual(record_id, 42)
        self.assertEqual(
            conn.query,
            'INSERT INTO users (email) VALUES (%s) RETURNING id'
        )
        self.assertEqual(conn.params, ('farmer@example.com',))

    def test_vercel_requires_persistent_database_url(self):
        with patch.dict(os.environ, {'VERCEL': '1'}, clear=False):
            with self.assertRaisesRegex(RuntimeError, 'DATABASE_URL'):
                database.get_db_connection()


if __name__ == '__main__':
    unittest.main()
