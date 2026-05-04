"""
Dynamic Pydantic input validation for the price estimator.
Builds validation models from trained pipeline feature metadata.
"""

from typing import Optional
from pydantic import BaseModel, Field, validator
import re


def _infer_field_info(feature_name, feature_values=None):
    """Infer validation constraints for a feature based on its name and data."""
    clean_name = feature_name.split('__', 1)[-1] if '__' in feature_name else feature_name
    name_lower = clean_name.lower()
    constraints = {
        'min_val': None,
        'max_val': None,
        'is_integer': False,
        'is_positive': False,
        'description': clean_name
    }

    if 'qual' in name_lower or 'qc' in name_lower:
        constraints['min_val'] = 1
        constraints['max_val'] = 10
        constraints['is_integer'] = True
        constraints['description'] = f"Quality rating (1-10)"
    elif 'cond' in name_lower:
        constraints['min_val'] = 1
        constraints['max_val'] = 10
        constraints['is_integer'] = True
        constraints['description'] = f"Condition rating (1-10)"

    area_keywords = ['area', 'sf', 'sqft', 'foot']
    if any(kw in name_lower for kw in area_keywords):
        constraints['min_val'] = 0
        constraints['is_positive'] = True
        constraints['description'] = f"Area measurement (sq ft)"

    count_keywords = ['bath', 'bed', 'car', 'fireplace', 'pool', 'garage', 'porch', 'kitchen', 'room']
    if any(kw in name_lower for kw in count_keywords):
        constraints['min_val'] = 0
        constraints['max_val'] = 20
        constraints['is_integer'] = True
        constraints['description'] = f"Count feature"

    year_keywords = ['year', 'yr', 'built', 'sold', 'remod']
    if any(kw in name_lower for kw in year_keywords):
        constraints['min_val'] = 1800
        constraints['max_val'] = 2030
        constraints['is_integer'] = True
        constraints['description'] = f"Year feature"

    if 'has' in name_lower:
        constraints['min_val'] = 0
        constraints['max_val'] = 1
        constraints['is_integer'] = True
        constraints['description'] = f"Binary flag (0 or 1)"

    lot_keywords = ['lot']
    if any(kw in name_lower for kw in lot_keywords):
        constraints['min_val'] = 0
        constraints['description'] = f"Lot measurement"

    if constraints['min_val'] is None and constraints['max_val'] is None:
        if feature_values is not None:
            constraints['min_val'] = float(feature_values.min())
            constraints['max_val'] = float(feature_values.max())
        else:
            constraints['min_val'] = 0
            constraints['description'] = f"Numeric feature"

    return constraints


def build_validation_model(feature_names, feature_values_dict=None):
    """
    Dynamically build a Pydantic BaseModel with constraints for each feature.

    Args:
        feature_names: list of feature names
        feature_values_dict: dict mapping feature name to array of values (for range inference)

    Returns:
        A Pydantic BaseModel class with validators
    """
    clean_names = [n.split('__', 1)[-1] for n in feature_names]
    clean_feature_values_dict = None
    if feature_values_dict:
        clean_feature_values_dict = {k.split('__', 1)[-1]: v for k, v in feature_values_dict.items()}

    fields = {}
    validators_dict = {}

    for i, feat in enumerate(clean_names):
        vals = None
        if clean_feature_values_dict and feat in clean_feature_values_dict:
            vals = clean_feature_values_dict[feat]
        elif feature_values_dict and feature_names[i] in feature_values_dict:
            vals = feature_values_dict[feature_names[i]]

    for feat in feature_names:
        vals = None
        if feature_values_dict and feat in feature_values_dict:
            vals = feature_values_dict[feat]

        info = _infer_field_info(feat, vals)

        field_args = {
            'description': info['description']
        }

        if info['min_val'] is not None:
            field_args['ge'] = info['min_val']
        if info['max_val'] is not None:
            field_args['le'] = info['max_val']

        fields[feat] = (float, Field(**field_args))

        if info['is_integer']:
            def make_int_validator(field_name):
                @validator(field_name)
                def check_int(cls, v):
                    if v != int(v):
                        raise ValueError(f'{field_name} must be an integer')
                    return v
                return check_int
            validators_dict[f'check_int_{feat}'] = make_int_validator(feat)

        if info['is_positive']:
            def make_positive_validator(field_name):
                @validator(field_name)
                def check_positive(cls, v):
                    if v < 0:
                        raise ValueError(f'{field_name} must be non-negative')
                    return v
                return check_positive
            validators_dict[f'check_pos_{feat}'] = make_positive_validator(feat)

    model = type(
        'InputValidationModel',
        (BaseModel,),
        {
            '__annotations__': {k: v[0] for k, v in fields.items()},
            **{k: v[1] for k, v in fields.items()},
            **validators_dict
        }
    )

    return model
