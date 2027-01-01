def _selectors(values):
    if not isinstance(values, (list, tuple)):
        raise ValueError('Split selectors must be a list of item-name fields.')
    result = set()
    for value in values:
        if not isinstance(value, str) or not value.rstrip('#').strip():
            raise ValueError('Split selectors must be non-empty strings.')
        result.add(value.rstrip('#'))
    return result


def split_item_names(item_names, test_prefixes, valid_prefixes):
    test_selectors = _selectors(test_prefixes)
    valid_selectors = _selectors(valid_prefixes)
    train_item_names, test_item_names, valid_item_names = [], [], []

    for item_name in item_names:
        field_path = item_name + '#'
        is_test = any(field_path.startswith(selector + '#') for selector in test_selectors)
        is_valid = any(field_path.startswith(selector + '#') for selector in valid_selectors)
        if is_test and is_valid:
            raise ValueError(f'Validation and test splits overlap: {item_name}')
        if is_test:
            test_item_names.append(item_name)
        if is_valid:
            valid_item_names.append(item_name)
        if not is_test and not is_valid:
            train_item_names.append(item_name)

    if test_selectors and not test_item_names:
        raise ValueError('Test selectors did not match any item names.')
    if valid_selectors and not valid_item_names:
        raise ValueError('Validation selectors did not match any item names.')

    return train_item_names, test_item_names, valid_item_names
